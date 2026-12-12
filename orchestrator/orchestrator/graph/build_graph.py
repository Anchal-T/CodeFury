"""Wires Manager ↔ Worker into one StateGraph (plan §3.1, §9 Phase 2).

The Manager decomposes its task, validates the children's dependency
graph, then hands execution to the completion-driven DAG driver, which
dispatches workers as prerequisites merge and reviews each report as it
lands. The graph itself is a single ``manager`` node: START -> manager ->
END.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING

from langgraph.constants import END, START
from langgraph.graph import StateGraph

from orchestrator import telemetry
from orchestrator.contracts import Report, Task
from orchestrator.execution.executor import Executor, RecoveryPlanner
from orchestrator.execution.tests_runner import TEST_TIMEOUT_S
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.governance.budget import BudgetTracker
from orchestrator.governance.retry_policy import RetryPolicy
from orchestrator.graph.dag_driver import DependencyScheduleDriver, ScheduleRunResult
from orchestrator.graph.decompose import Decomposer
from orchestrator.graph.dependency_scheduler import (
    DependencyGraphError,
    DependencyScheduler,
)
from orchestrator.graph.manager import ReviewDecision, finalize_parent
from orchestrator.graph.merge_gate import conflict_blocker
from orchestrator.graph.outcome_recorder import IntegrationGate
from orchestrator.graph.state import OrchestratorState
from orchestrator.graph.worker_attempts import WorkerAttemptRegistry
from orchestrator.graph.worker_node import make_worker_runner
from orchestrator.memory.store import StateStore

if TYPE_CHECKING:
    from orchestrator.config import CriticConfig
    from orchestrator.logging_setup import RunLogger


def build_graph(
    *,
    store: StateStore,
    worktrees: WorktreeManager,
    executor: Executor,
    repo_id: str,
    base_sha_provider: Callable[[], str],
    worker_timeout_s: float,
    decomposer: Decomposer,
    retry_policy: RetryPolicy,
    test_command: list[str],
    max_workers: int = 3,
    tests_timeout: float = TEST_TIMEOUT_S,
    worker_semaphore=None,
    knowledge=None,
    domains_dir=None,
    budget: BudgetTracker | None = None,
    runlog: "RunLogger | None" = None,
    memory=None,
    critic: "CriticConfig | None" = None,
    review_resolver: Callable[[str, int, bool], None] | None = None,
    attempt_registry: WorkerAttemptRegistry | None = None,
    dynamic_tasks: asyncio.Queue[Task | None] | None = None,
):
    """Assemble and compile the Manager/Worker StateGraph with injected deps.

    ``worker_semaphore`` lets a caller share one concurrency cap across
    graphs (the Domain Lead passes its own so the global worker budget holds).
    ``knowledge`` + ``domains_dir`` wire Tier-1 memory into worker prompts
    (Phase 5). ``budget`` gates dispatch when a level's tokens are exhausted;
    ``runlog`` receives merge/retry/report/task events (Phase 6); ``critic``
    (Phase 11) enables the deterministic report critic and its strict policy.
    ``dynamic_tasks`` optionally feeds extra worker tasks into the DAG while
    it runs (``None`` on the queue closes the feed).
    """
    worker_runner = make_worker_runner(
        store=store,
        executor=executor,
        repo_id=repo_id,
        base_sha_provider=base_sha_provider,
        worker_timeout_s=worker_timeout_s,
        test_command=test_command,
        max_workers=max_workers,
        tests_timeout=tests_timeout,
        semaphore=worker_semaphore,
        knowledge=knowledge,
        domains_dir=domains_dir,
        budget=budget,
        runlog=runlog,
        memory=memory,
        critic=critic,
        attempt_registry=attempt_registry,
    )

    def _result(
        parent: Task, merged: list[str], blockers: list[str], attempts: dict
    ) -> dict:
        """One structured summary per finished manager — the Phase 3 nesting
        contract a Domain Lead consumes to attribute outcomes per manager."""
        return {
            "task_id": parent.id,
            "final_status": parent.status,
            "merged": list(merged),
            "blockers": list(blockers),
            "attempts": dict(attempts),
        }

    def _fail_fast(parent: Task, blockers: list[str]) -> dict:
        """Finalize a parent that never dispatched, with the full state shape."""
        decision = ReviewDecision(blockers=blockers, all_done=True)
        finalize_parent(
            parent=parent,
            decision=decision,
            reports=[],
            store=store,
            repo_root=worktrees.repo_root,
            test_command=test_command,
            runlog=runlog,
        )
        return {
            "worker_tasks": [],
            "reports": [],
            "attempts": {},
            "merged": [],
            "dispatched": [],
            "failed": [],
            "blocked": [],
            "blockers": list(blockers),
            "retrying": [],
            "final_status": parent.status,
            "manager_results": [_result(parent, [], blockers, {})],
        }

    def _resume_plan(
        children: list[Task],
    ) -> tuple[
        list[Task],
        DependencyScheduler,
        dict[str, int],
        list[Report],
        list[str],
        dict[str, tuple[int, str]],
        dict[str, tuple[int, str, Report]],
    ]:
        """Seed a scheduler from persisted children after a crash/kill-9.

        Terminal partitions come from durable decisions, never from a
        worker's per-attempt task status alone: ``done`` means the manager
        merged the child, and a ``failed`` completion event means the
        manager terminally failed it. A child whose worker merely
        persisted a failing report (status ``failed``, retries possibly
        remaining, no completion event) is schedulable again: its report
        is recovered for review, or its undecided dispatch is re-executed
        at the same attempt with the pinned base_sha.
        """
        events = store.schedule_events_for_tasks([c.id for c in children])
        prior_attempts: dict[str, int] = {}
        dispatches: dict[str, list[tuple[int, str]]] = {}
        completions: dict[str, dict[int, str]] = {}
        for event in events:
            tid = event["task_id"]
            if event["event_type"] == "dispatch":
                prior_attempts[tid] = max(prior_attempts.get(tid, 0), event["attempt"])
                dispatches.setdefault(tid, []).append(
                    (event["attempt"], event["base_sha"] or "")
                )
            elif event["event_type"] == "completion":
                completions.setdefault(tid, {})[event["attempt"]] = (
                    event["outcome"] or ""
                )
        unknown_ids = {
            tid for tid, outcomes in completions.items() if "unknown" in outcomes.values()
        }
        terminal_failed_ids = {
            tid for tid, outcomes in completions.items() if "failed" in outcomes.values()
        }
        decision_for = getattr(store, "merge_decision", None)

        def awaiting_release(tid: str) -> bool:
            # Git and the review can commit before the caller releases the
            # worker. Replay its stored report through normal Manager cleanup.
            attempt = prior_attempts.get(tid)
            return bool(
                attempt and attempt not in completions.get(tid, {})
                and callable(decision_for) and decision_for(tid, attempt)
            )

        already_merged = [
            c.id for c in children if c.status == "done" and not awaiting_release(c.id)
        ]
        merged_set = set(already_merged)
        already_unknown = [
            c.id for c in children if c.id in unknown_ids and c.id not in merged_set
        ]
        unknown_set = set(already_unknown)
        already_failed = [
            c.id
            for c in children
            if c.id in terminal_failed_ids
            and c.id not in merged_set
            and c.id not in unknown_set
        ]
        known_terminal = set(already_merged) | set(already_failed) | set(already_unknown)
        schedulable = [c for c in children if c.id not in known_terminal]
        scheduler = DependencyScheduler(
            schedulable,
            already_merged=already_merged,
            already_failed=already_failed,
            already_unknown=already_unknown,
        )
        outstanding_attempts: dict[str, tuple[int, str]] = {}
        recovered_reports: dict[str, tuple[int, str, Report]] = {}
        for child in schedulable:
            completed = completions.get(child.id, {})
            pending = [
                (attempt, base_sha)
                for attempt, base_sha in sorted(dispatches.get(child.id, []))
                if attempt not in completed and base_sha
            ]
            if not pending:
                continue
            attempt, base_sha = pending[-1]
            # A persisted report beyond the completed attempts belongs to
            # the outstanding dispatch: recover it for review instead of
            # re-running (and discarding) completed worker output.
            if store.count_reports(child.id) > len(completed):
                report = store.latest_report(child.id)
                if report is not None:
                    recovered_reports[child.id] = (attempt, base_sha, report)
                    continue
            outstanding_attempts[child.id] = (attempt, base_sha)
        persisted_reports: list[Report] = []
        for child in children:
            if child.id in known_terminal:
                report = store.latest_report(child.id)
                if report is not None:
                    persisted_reports.append(report)
        persisted_blockers = [
            f"worker {tid} outcome unknown" for tid in already_unknown
        ]
        for tid in already_failed:
            latest = store.latest_report(tid)
            decision = (
                decision_for(tid, prior_attempts.get(tid, 0))
                if callable(decision_for) else None
            )
            if decision and decision["outcome"] == "conflict":
                persisted_blockers.append(conflict_blocker(tid, decision["conflicts"]))
            elif decision and decision["outcome"] == "rejected":
                persisted_blockers.append(f"merge failed for {tid}: {decision['error']}")
            elif latest is not None and latest.blockers:
                persisted_blockers.extend(latest.blockers)
            else:
                persisted_blockers.append(f"worker {tid} failed")
        return (
            children,
            scheduler,
            prior_attempts,
            persisted_reports,
            persisted_blockers,
            outstanding_attempts,
            recovered_reports,
        )

    async def _run_scheduler(
        scheduler: DependencyScheduler,
        prior_attempts: dict[str, int],
        *,
        outstanding_attempts: dict[str, tuple[int, str]] | None = None,
        recovered_reports: dict[str, tuple[int, str, Report]] | None = None,
    ) -> ScheduleRunResult:
        if outstanding_attempts and isinstance(executor, RecoveryPlanner):
            # Claims change task insertion order. If all local runners wait for
            # admission, nobody can collect the workers holding those slots.
            bound, wait_s = executor.recovery_hints(
                {tid: attempt for tid, (attempt, _) in outstanding_attempts.items()}
            )
            outstanding_attempts = dict(
                sorted(outstanding_attempts.items(), key=lambda item: item[0] not in bound)
            )
            # Wait once, without a lock. A live owner renewing during this
            # interval still wins: the usual fenced claim remains mandatory.
            if wait_s > 0:
                await asyncio.sleep(wait_s)
        return await DependencyScheduleDriver(
            scheduler=scheduler,
            worker_runner=worker_runner,
            store=store,
            worktrees=worktrees,
            retry_policy=retry_policy,
            base_sha_provider=base_sha_provider,
            runlog=runlog,
            critic=critic,
            review_resolver=review_resolver,
            integration=IntegrationGate(worktrees.repo_root, test_command, tests_timeout),
            dynamic_tasks=dynamic_tasks,
            prior_attempts=prior_attempts,
            outstanding_attempts=outstanding_attempts,
            recovered_reports=recovered_reports,
        ).run()

    def _stored_final_state(parent: Task) -> dict | None:
        """Stored terminal state for an already-finalized parent, if any."""
        stored_parent = store.get_task(parent.id)
        status = stored_parent.status if stored_parent is not None else parent.status
        if status not in ("review", "failed") and parent.status not in (
            "review",
            "failed",
        ):
            return None
        latest = store.latest_report(parent.id)
        if latest is None:
            return None
        persisted = store.tasks_by_parent(parent.id)
        if not all(c.status in ("done", "failed") for c in persisted):
            return None
        attempts: dict[str, int] = {}
        dispatched: list[str] = []
        for event in store.schedule_events_for_tasks([c.id for c in persisted]):
            if event["event_type"] != "dispatch":
                continue
            tid = event["task_id"]
            attempts[tid] = max(attempts.get(tid, 0), event["attempt"])
            if tid not in dispatched:
                dispatched.append(tid)
        reports: list[Report] = []
        for child in persisted:
            report = store.latest_report(child.id)
            if report is not None:
                reports.append(report)
        merged = [c.id for c in persisted if c.status == "done"]
        effective_parent = stored_parent if stored_parent is not None else parent
        return {
            "worker_tasks": [task.model_dump() for task in persisted],
            "reports": [report.model_dump() for report in reports],
            "attempts": attempts,
            "merged": merged,
            "dispatched": dispatched,
            "failed": [c.id for c in persisted if c.status == "failed"],
            "blocked": [],
            "blockers": list(latest.blockers),
            "retrying": [],
            "final_status": status,
            "manager_results": [
                _result(effective_parent, merged, latest.blockers, attempts)
            ],
        }

    def _finalize_and_build_state(
        parent: Task,
        children: list[Task],
        result: ScheduleRunResult,
        *,
        persisted_reports: list[Report],
        persisted_blockers: list[str],
    ) -> dict:
        seen: set[str] = set()
        all_tasks: list[Task] = []
        for task in [*children, *result.tasks]:
            if task.id not in seen:
                seen.add(task.id)
                all_tasks.append(task)
        all_reports = [*persisted_reports, *result.reports]
        run_blockers = [*persisted_blockers, *result.blockers]
        decision = ReviewDecision(
            merged=result.merged,
            retry=[],
            failed=[*result.failed, *result.unknown],
            blocked=result.blocked,
            blockers=run_blockers,
            all_done=True,
        )
        finalize_parent(
            parent=parent,
            decision=decision,
            reports=all_reports,
            store=store,
            repo_root=worktrees.repo_root,
            test_command=test_command,
            runlog=runlog,
        )
        latest = store.latest_report(parent.id)
        blockers = latest.blockers if latest is not None else run_blockers
        return {
            "worker_tasks": [task.model_dump() for task in all_tasks],
            "reports": [report.model_dump() for report in all_reports],
            "attempts": dict(result.attempts),
            "merged": list(result.merged),
            "dispatched": list(result.dispatched),
            "failed": [*result.failed, *result.unknown],
            "blocked": list(result.blocked),
            "blockers": list(blockers),
            "retrying": [],
            "final_status": parent.status,
            "manager_results": [
                _result(parent, result.merged, blockers, result.attempts)
            ],
        }

    async def manager(state: OrchestratorState) -> dict:
        parent = Task.model_validate(state["manager_task"])
        stored_state = _stored_final_state(parent)
        if stored_state is not None:
            return stored_state
        parent.status = "in_progress"
        store.save_task(parent)
        persisted = store.tasks_by_parent(parent.id)
        prior_attempts: dict[str, int] = {}
        persisted_reports: list[Report] = []
        persisted_blockers: list[str] = []
        outstanding_attempts: dict[str, tuple[int, str]] = {}
        recovered_reports: dict[str, tuple[int, str, Report]] = {}
        if persisted:
            (
                children,
                scheduler,
                prior_attempts,
                persisted_reports,
                persisted_blockers,
                outstanding_attempts,
                recovered_reports,
            ) = _resume_plan(persisted)
        else:
            shared = getattr(store, "role_context", None)
            if shared is None:
                children = decomposer.decompose(parent)
            else:
                context = await asyncio.to_thread(
                    shared.plan, "manager", parent, repo_id, base_sha_provider
                )
                children = decomposer.decompose(parent, context=context)
            if not children:
                return _fail_fast(parent, ["manager produced no sub-tasks"])
            try:
                scheduler = DependencyScheduler(children)
            except DependencyGraphError as exc:
                return _fail_fast(parent, [f"invalid task dependency graph: {exc}"])
            for child in children:
                store.save_task(child)
        with telemetry.span("manager.run", task_id=parent.id):
            result = await _run_scheduler(
                scheduler,
                prior_attempts,
                outstanding_attempts=outstanding_attempts,
                recovered_reports=recovered_reports,
            )
        return _finalize_and_build_state(
            parent,
            children,
            result,
            persisted_reports=persisted_reports,
            persisted_blockers=persisted_blockers,
        )

    builder = StateGraph(OrchestratorState)
    builder.add_node("manager", manager)
    builder.add_edge(START, "manager")
    builder.add_edge("manager", END)
    return builder.compile()
