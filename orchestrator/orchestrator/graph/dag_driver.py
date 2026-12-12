"""Asyncio completion-driven DAG driver for manager worker tasks.

Zero whole-batch barrier: ``asyncio.wait(FIRST_COMPLETED)`` dispatches
dependents as soon as prerequisites merge. Every dispatch/completion is
recorded in the store first, so duplicates can never re-fire.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from orchestrator import telemetry
from orchestrator.config_models import CriticConfig
from orchestrator.contracts import Report, Task
from orchestrator.execution.executor import AdmissionPendingError, ExecutionOutcomeUnknownError
from orchestrator.execution.integration_gate import IntegrationGate
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.governance.retry_policy import RetryPolicy
from orchestrator.graph.dependency_scheduler import (
    CompletionResult,
    DependencyGraphError,
    DependencyScheduler,
    TaskScheduleStatus,
)
from orchestrator.graph.manager import review_single_report
from orchestrator.graph.merge_gate import run_review
from orchestrator.graph.worker_node import WorkerAttemptRunner
from orchestrator.memory.store import StateStore

if TYPE_CHECKING:
    from orchestrator.logging_setup import RunLogger

__all__ = ["DependencyScheduleDriver", "ScheduleRunResult"]

_InFlight = dict[asyncio.Task[Report], tuple[Task, int]]


@dataclass(frozen=True, slots=True)
class ScheduleRunResult:
    """Terminal outcome of one dependency-driven schedule run."""

    tasks: list[Task]
    reports: list[Report]
    attempts: dict[str, int]
    dispatched: list[str]
    merged: list[str]
    failed: list[str]
    blocked: list[str]
    unknown: list[str]
    blockers: list[str]


class DependencyScheduleDriver:
    """Runs worker attempts against a dependency scheduler until terminal.

    Owns the in-flight set, retry feedback, and aggregate blockers. The
    ``handle_*_completion`` methods are safe to call directly: the durable
    completion record dedupes repeats before any review/merge/retry.
    """

    def __init__(
        self,
        scheduler: DependencyScheduler,
        worker_runner: WorkerAttemptRunner,
        *,
        store: StateStore,
        worktrees: WorktreeManager,
        retry_policy: RetryPolicy,
        base_sha_provider: Callable[[], str],
        runlog: RunLogger | None = None,
        critic: CriticConfig | None = None,
        review_resolver: Callable[[str, int, bool], None] | None = None,
        integration: IntegrationGate | None = None,
        dynamic_tasks: asyncio.Queue[Task | None] | None = None,
        prior_attempts: dict[str, int] | None = None,
        outstanding_attempts: dict[str, tuple[int, str]] | None = None,
        recovered_reports: dict[str, tuple[int, str, Report]] | None = None,
    ) -> None:
        self._scheduler = scheduler
        self._worker_runner = worker_runner
        self._store = store
        self._worktrees = worktrees
        self._retry_policy = retry_policy
        self._base_sha_provider = base_sha_provider
        self._runlog = runlog
        self._critic = critic
        self._review_resolver = review_resolver
        self._integration = integration
        self._dynamic_tasks = dynamic_tasks
        self._queue_closed = dynamic_tasks is None
        self._prior_attempts: dict[str, int] = dict(prior_attempts or {})
        # Crash recovery: dispatch recorded but no completion recorded.
        # ``outstanding_attempts`` re-executes that same attempt (pinned
        # base_sha) because the worker died before persisting a report;
        # ``recovered_reports`` re-reviews the persisted report instead of
        # re-running the worker, so completed work is never discarded and
        # no attempt is ever incremented past an undecided dispatch.
        self._outstanding: dict[str, tuple[int, str]] = dict(
            outstanding_attempts or {}
        )
        self._recovered: dict[str, tuple[int, str, Report]] = dict(
            recovered_reports or {}
        )
        self._reports: list[Report] = []
        self._attempts: dict[str, int] = dict(self._prior_attempts)
        self._dispatched: list[str] = []
        self._feedback: dict[str, str] = {}
        self._blockers: list[str] = []

    async def run(self) -> ScheduleRunResult:
        """Drive the scheduler to a terminal state and return its outcome."""
        self._mark_initially_blocked()
        await self._recover_reports()
        in_flight: _InFlight = {}
        queue_task: asyncio.Task[Task | None] | None = None
        try:
            while True:
                queue_task = await self._settle_queue_task(queue_task)
                self._drain_dynamic_queue()
                self._dispatch_ready(in_flight)
                if self._scheduler.is_terminal and not in_flight:
                    break
                if not in_flight:
                    raise RuntimeError(
                        f"dependency scheduler stalled with pending tasks "
                        f"{self._scheduler.pending_ids} and no running workers"
                    )
                queue_task = self._await_queue_task(queue_task, in_flight)
                done, _ = await asyncio.wait(
                    set(in_flight) | ({queue_task} if queue_task else set()),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if queue_task is not None and queue_task in done:
                    self._consume_queue_task(queue_task)
                    queue_task = None
                await self._handle_worker_completions(done, in_flight)
        finally:
            await self._cancel_pending(queue_task, in_flight)
        return ScheduleRunResult(
            tasks=self._scheduler.tasks,
            reports=list(self._reports),
            attempts=dict(self._attempts),
            dispatched=list(self._dispatched),
            merged=self._scheduler.merged_ids,
            failed=self._scheduler.failed_ids,
            blocked=self._scheduler.blocked_ids,
            unknown=self._scheduler.unknown_ids,
            blockers=[*self._blockers, *self._scheduler.blocked_blockers()],
        )

    def handle_unknown_completion(self, task: Task, attempt: int) -> CompletionResult:
        """Record an outcome-unknown attempt; block its dependents."""
        if not self._scheduler.can_accept_completion(task.id, attempt):
            return CompletionResult(accepted=False)
        if not self._store.record_completion_event(task.id, attempt, "unknown"):
            return CompletionResult(accepted=False)
        result = self._scheduler.record_unknown(task.id, attempt)
        if not result.accepted:
            return result
        telemetry.unknown()
        self._blockers.append(f"worker {task.id} attempt {attempt} outcome unknown")
        self._store.set_task_status(task.id, "failed")
        self._fail_newly_blocked(result)
        return result

    def handle_report_completion(self, task: Task, attempt: int, report: Report) -> CompletionResult:
        """Review one report once and record its scheduler outcome."""
        if not self._scheduler.can_accept_completion(task.id, attempt):
            return CompletionResult(accepted=False)
        if self._has_durable_completion(task.id, attempt):
            return CompletionResult(accepted=False)
        self._reports.append(report)
        with telemetry.span("manager.review", task_id=task.id, attempt=attempt):
            outcome = review_single_report(
                task=task,
                report=report,
                attempt=attempt,
                worktrees=self._worktrees,
                retry_policy=self._retry_policy,
                store=self._store,
                runlog=self._runlog,
                critic=self._critic,
                review_resolver=self._review_resolver,
                integration=self._integration,
            )
        if outcome.status == "merged":
            result = self._scheduler.record_merged(task.id, attempt)
            self._store.record_completion_event(task.id, attempt, "merged")
            return result
        if outcome.status == "retry":
            self._feedback[task.id] = outcome.feedback
            result = self._scheduler.record_retry(task.id, attempt)
            self._store.record_completion_event(task.id, attempt, "retry")
            return result
        self._blockers.extend(outcome.blockers)
        result = self._scheduler.record_failed(task.id, attempt)
        self._store.record_completion_event(task.id, attempt, "failed")
        self._fail_newly_blocked(result)
        return result

    def _has_durable_completion(self, task_id: str, attempt: int) -> bool:
        events = self._store.schedule_events_for_tasks([task_id])
        return any(
            event["event_type"] == "completion" and event["attempt"] == attempt
            for event in events
        )

    def _mark_initially_blocked(self) -> None:
        for task in self._scheduler.tasks:
            if self._scheduler.status(task.id) is TaskScheduleStatus.BLOCKED:
                self._store.set_task_status(task.id, "failed")

    def _drain_dynamic_queue(self) -> None:
        if self._dynamic_tasks is None or self._queue_closed:
            return
        while True:
            try:
                item = self._dynamic_tasks.get_nowait()
            except asyncio.QueueEmpty:
                return
            if item is None:
                self._queue_closed = True
                return
            self._insert_dynamic_task(item)

    def _insert_dynamic_task(self, task: Task) -> None:
        try:
            self._scheduler.add_task(task)
        except DependencyGraphError as exc:
            self._blockers.append(f"dynamic task insertion rejected ({task.id}): {exc}")
            return
        self._store.save_task(self._scheduler.get_task(task.id))
        if self._scheduler.status(task.id) is TaskScheduleStatus.BLOCKED:
            self._store.set_task_status(task.id, "failed")

    async def _recover_reports(self) -> None:
        """Review reports persisted before a crash, without re-running workers.

        Each recovered attempt is pinned via ``mark_dispatched`` first, so
        the normal completion path (durable dedupe, review, scheduler
        record) applies exactly as if the worker had just returned.
        """
        for task_id, (attempt, base_sha, report) in self._recovered.items():
            try:
                task = self._scheduler.get_task(task_id)
            except KeyError:
                continue
            if not self._scheduler.mark_dispatched(task_id, attempt, base_sha):
                continue
            self._prior_attempts[task_id] = attempt
            self._attempts[task_id] = max(self._attempts.get(task_id, 0), attempt)
            if task_id not in self._dispatched:
                self._dispatched.append(task_id)
            await run_review(self._store, self.handle_report_completion, task, attempt, report)

    def _dispatch_outstanding(self, in_flight: _InFlight) -> None:
        """Re-execute undecided dispatched attempts at their pinned base."""
        for task_id, (attempt, base_sha) in list(self._outstanding.items()):
            del self._outstanding[task_id]
            try:
                task = self._scheduler.get_task(task_id)
            except KeyError:
                continue
            if self._scheduler.status(task_id) is not TaskScheduleStatus.PENDING:
                continue
            if not self._scheduler.mark_dispatched(task_id, attempt, base_sha):
                continue
            self._launch(task, attempt, base_sha, in_flight)

    def _launch(
        self, task: Task, attempt: int, base_sha: str, in_flight: _InFlight
    ) -> None:
        self._prior_attempts[task.id] = attempt
        feedback = self._feedback.pop(task.id, "")
        fut = asyncio.create_task(
            self._worker_runner(
                task, attempt=attempt, feedback=feedback, base_sha=base_sha
            )
        )
        in_flight[fut] = (task, attempt)
        self._dispatched.append(task.id)
        self._attempts[task.id] = max(self._attempts.get(task.id, 0), attempt)

    def _dispatch_ready(self, in_flight: _InFlight) -> None:
        self._dispatch_outstanding(in_flight)
        for task in self._scheduler.ready():
            attempt = max(
                self._scheduler.attempts_made(task.id),
                self._prior_attempts.get(task.id, 0),
            ) + 1
            # Captured on the event-loop thread between merges, so the pin
            # is the verified integration HEAD after prerequisite merges.
            base_sha = self._base_sha_provider()
            if not self._store.record_dispatch_attempt(task.id, attempt, base_sha):
                continue
            if not self._scheduler.mark_dispatched(task_id=task.id, attempt=attempt, base_sha=base_sha):
                continue
            self._launch(task, attempt, base_sha, in_flight)

    def _await_queue_task(
        self, queue_task: asyncio.Task[Task | None] | None, in_flight: _InFlight
    ) -> asyncio.Task[Task | None] | None:
        if self._dynamic_tasks is None or self._queue_closed or queue_task is not None:
            return queue_task
        return asyncio.create_task(self._dynamic_tasks.get())

    def _consume_queue_task(self, queue_task: asyncio.Task[Task | None]) -> None:
        item = queue_task.result()
        if item is None:
            self._queue_closed = True
        else:
            self._insert_dynamic_task(item)

    async def _settle_queue_task(
        self, queue_task: asyncio.Task[Task | None] | None
    ) -> asyncio.Task[Task | None] | None:
        """Insert a task queued while the last worker was completing.

        A task put into the queue wakes the pending getter without running
        it; awaiting that getter here lets a terminal scheduler drain it
        (and keep running) instead of exiting with it undispatched.
        """
        if queue_task is None or self._dynamic_tasks is None:
            return queue_task
        if queue_task.done():
            if not queue_task.cancelled():
                self._consume_queue_task(queue_task)
            return None
        if not self._dynamic_tasks.empty():
            item = await queue_task
            if item is None:
                self._queue_closed = True
            else:
                self._insert_dynamic_task(item)
            return None
        return queue_task

    async def _handle_worker_completions(
        self, done: set[asyncio.Task[Report]], in_flight: _InFlight
    ) -> None:
        finished = [fut for fut in done if fut in in_flight]
        finished.sort(key=lambda fut: (in_flight[fut][0].id, in_flight[fut][1]))
        for fut in finished:
            task, attempt = in_flight.pop(fut)
            try:
                report = fut.result()
            except AdmissionPendingError:
                # This is not an ambiguous worker result. Leave the original
                # dispatch outstanding for resume, without failing its children.
                raise
            except ExecutionOutcomeUnknownError:
                self.handle_unknown_completion(task, attempt)
            else:
                await run_review(self._store, self.handle_report_completion, task, attempt, report)

    def _fail_newly_blocked(self, result: CompletionResult) -> None:
        for blocked_id in result.newly_blocked:
            self._store.set_task_status(blocked_id, "failed")

    @staticmethod
    async def _cancel_pending(
        queue_task: asyncio.Task[Task | None] | None, in_flight: _InFlight
    ) -> None:
        for fut in in_flight:
            fut.cancel()
        if queue_task is not None:
            queue_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await queue_task