"""Level 0 — Worker node: one agent subprocess in an isolated git worktree.

Phase 1 pipeline (plan §9): Task → agent runs in a worktree → tests run →
Report saved to the configured state store. The worker command, test command, store and worktree
manager are all injected, so the loop is unit-testable without a real LLM.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING

from orchestrator import telemetry
from orchestrator.contracts import Report, Task
from orchestrator.execution.attempt_heartbeat import (
    AttemptAlreadyClaimedError,
    AttemptHeartbeat,
    AttemptLeaseLostError,
)
from orchestrator.execution.executor import (
    ContextRevisionProvider,
    ExecutionOutcomeUnknownError,
    ExecutionRequest,
    ExecutionResult,
    Executor,
)
from orchestrator.execution.runner import tokens_from_output
from orchestrator.execution.tests_runner import TEST_TIMEOUT_S
from orchestrator.governance.budget import BudgetTracker
from orchestrator.graph.critic import criticize
from orchestrator.graph.worker_attempts import WorkerAttemptRegistry
from orchestrator.graph.worker_attempt_leases import (
    claim_attempt as _claim_attempt,
    best_effort_side_effect,
    ensure_task_persisted,
    persist_attempt_report as _persist_attempt_report,
)
from orchestrator.memory.store import StateStore
from orchestrator.prompts import build_worker_prompt

if TYPE_CHECKING:
    from orchestrator.config import CriticConfig
    from orchestrator.logging_setup import RunLogger
    from orchestrator.memory.vector import VectorMemory


SUMMARY_MAX_CHARS = 500


def _summarize(result: ExecutionResult) -> str:
    parts = [
        f"worker exit={result.worker_exit_code}, tests {'passed' if result.tests_passed else 'failed'}"
    ]
    if result.worker_timed_out:
        parts.insert(0, f"worker timed out after {(result.worker_duration_s or 0):.0f}s")
    worker_tail = (result.stdout or result.stderr).strip()
    if worker_tail:
        parts.append(worker_tail[:SUMMARY_MAX_CHARS])
    if not result.tests_passed and result.test_output:
        parts.append("test output tail:\n" + result.test_output[-SUMMARY_MAX_CHARS:])
    if result.error:
        parts.append(f"execution error: {result.error}")
    return "\n".join(parts)


def _blockers(result: ExecutionResult) -> list[str]:
    if result.state == "cancelled":
        return ["execution cancelled before launch"]
    blockers: list[str] = []
    if result.worker_timed_out:
        blockers.append("worker subprocess timed out")
    elif result.worker_exit_code not in (None, 0):
        blockers.append(f"worker subprocess exited with code {result.worker_exit_code}")
    if result.test_timed_out:
        blockers.append("tests timed out in worktree")
    elif result.test_exit_code is not None and not result.tests_passed:
        blockers.append("tests failed in worktree")
    if result.blocked_marker:
        blockers.append("worker wrote BLOCKED.md")
    if result.error:
        blockers.append(f"execution error: {result.error}")
    return blockers


def run_worker_task(
    task: Task,
    *,
    store: StateStore,
    executor: Executor,
    repo_id: str,
    base_sha_provider: Callable[[], str],
    worker_timeout_s: float,
    test_command: list[str],
    attempt: int = 1,
    tests_timeout: float = TEST_TIMEOUT_S,
    knowledge_context: str = "",
    feedback: str = "",
    budget: BudgetTracker | None = None,
    runlog: "RunLogger | None" = None,
    memory: "VectorMemory | None" = None,
    critic: "CriticConfig | None" = None,
    attempt_registry: WorkerAttemptRegistry | None = None,
    base_sha: str | None = None,
    attempt_lease_seconds: int = 30,
) -> Report:
    """Submit one attempt and persist its report exactly once in this process."""
    registry = attempt_registry or WorkerAttemptRegistry()
    key = (repo_id, task.id, attempt)
    return registry.run_once(
        key,
        lambda: _run_worker_attempt(
            task,
            store=store,
            executor=executor,
            repo_id=repo_id,
            base_sha_provider=base_sha_provider,
            worker_timeout_s=worker_timeout_s,
            test_command=test_command,
            attempt=attempt,
            attempt_lease_seconds=attempt_lease_seconds,
            tests_timeout=tests_timeout,
            knowledge_context=knowledge_context,
            feedback=feedback,
            base_sha=base_sha,
            budget=budget,
            runlog=runlog,
            memory=memory,
            critic=critic,
        ),
    )


def _run_worker_attempt(
    task: Task,
    *,
    store: StateStore,
    executor: Executor,
    repo_id: str,
    base_sha_provider: Callable[[], str],
    worker_timeout_s: float,
    test_command: list[str],
    attempt: int,
    attempt_lease_seconds: int,
    tests_timeout: float,
    knowledge_context: str,
    feedback: str,
    budget: BudgetTracker | None,
    runlog: "RunLogger | None",
    memory: "VectorMemory | None",
    critic: "CriticConfig | None",
    base_sha: str | None = None,
) -> Report:
    ensure_task_persisted(store, task)
    with telemetry.span("attempt.claim", task_id=task.id, attempt=attempt):
        lease = _claim_attempt(
            store, task.id, attempt, lease_seconds=attempt_lease_seconds
        )
    task.status = "in_progress"
    if lease is None:
        store.save_task(task)
    try:
        return _run_pipeline(
            task,
            store=store,
            executor=executor,
            repo_id=repo_id,
            base_sha_provider=base_sha_provider,
            worker_timeout_s=worker_timeout_s,
            test_command=test_command,
            attempt=attempt,
            attempt_lease=lease,
            attempt_lease_seconds=attempt_lease_seconds,
            tests_timeout=tests_timeout,
            knowledge_context=knowledge_context,
            feedback=feedback,
            budget=budget,
            runlog=runlog,
            memory=memory,
            critic=critic,
            base_sha=base_sha,
        )
    except (
        ExecutionOutcomeUnknownError,
        AttemptAlreadyClaimedError,
        AttemptLeaseLostError,
    ):
        raise
    except Exception as exc:
        report = Report(
            task_id=task.id,
            agent=f"worker:{task.id}",
            summary=f"pipeline error: {exc!r}",
            diff_ref=None,
            tests_passed=False,
            tokens_used=0,
            blockers=[f"pipeline error: {exc}"],
        )
        _persist_attempt_report(store, task, report, "failed", lease)
        return report


def _run_pipeline(
    task: Task,
    *,
    store: StateStore,
    executor: Executor,
    repo_id: str,
    base_sha_provider: Callable[[], str],
    worker_timeout_s: float,
    test_command: list[str],
    attempt: int,
    attempt_lease: object | None,
    attempt_lease_seconds: int,
    tests_timeout: float,
    knowledge_context: str = "",
    feedback: str = "",
    budget: BudgetTracker | None = None,
    runlog: "RunLogger | None" = None,
    memory: "VectorMemory | None" = None,
    critic: "CriticConfig | None" = None,
    base_sha: str | None = None,
) -> Report:
    """Run the pipeline with the lease heartbeat covering its whole duration.

    Renewal starts before the budget dispatch wait — that wait can outlast
    the lease when a capped level serializes workers — and stops only
    after the fenced report below has been published.
    """
    with ExitStack() as stack:
        heartbeat = None
        if attempt_lease is not None:
            heartbeat = stack.enter_context(
                AttemptHeartbeat(store, attempt_lease, attempt_lease_seconds)  # type: ignore[arg-type]
            )
        return _run_pipeline_body(
            task,
            store=store,
            executor=executor,
            repo_id=repo_id,
            base_sha_provider=base_sha_provider,
            worker_timeout_s=worker_timeout_s,
            test_command=test_command,
            attempt=attempt,
            attempt_lease=attempt_lease,
            heartbeat=heartbeat,
            tests_timeout=tests_timeout,
            knowledge_context=knowledge_context,
            feedback=feedback,
            budget=budget,
            runlog=runlog,
            memory=memory,
            critic=critic,
            base_sha=base_sha,
        )


def _run_pipeline_body(
    task: Task,
    *,
    store: StateStore,
    executor: Executor,
    repo_id: str,
    base_sha_provider: Callable[[], str],
    worker_timeout_s: float,
    test_command: list[str],
    attempt: int,
    attempt_lease: object | None,
    heartbeat: AttemptHeartbeat | None,
    tests_timeout: float,
    knowledge_context: str = "",
    feedback: str = "",
    budget: BudgetTracker | None = None,
    runlog: "RunLogger | None" = None,
    memory: "VectorMemory | None" = None,
    critic: "CriticConfig | None" = None,
    base_sha: str | None = None,
) -> Report:
    def publish(report: Report, status: str) -> None:
        lease: object | None = attempt_lease
        if heartbeat is not None:
            heartbeat.raise_if_lost()
            lease = heartbeat.lease
        _persist_attempt_report(store, task, report, status, lease)

    if runlog is not None:
        runlog.event("task_start", task_id=task.id, level=task.level)

    dispatch = budget.dispatch(task.level) if budget is not None else nullcontext(True)
    with dispatch as allowed:
        if not allowed:
            report = Report(
                task_id=task.id,
                agent=f"worker:{task.id}",
                summary="skipped: level token budget exhausted",
                diff_ref=None,
                tests_passed=False,
                tokens_used=0,
                blockers=[budget.blocker(task.level)],  # type: ignore[union-attr]
            )
            publish(report, "failed")
            if runlog is not None:
                best_effort_side_effect(
                    task.id,
                    "task-end logging",
                    lambda: runlog.event(
                        "task_end", task_id=task.id, status=task.status
                    ),
                )
            return report

        resolved_base_sha = base_sha if base_sha is not None else base_sha_provider()
        shared = getattr(store, "role_context", None)
        prompt = build_worker_prompt(task, knowledge_context if shared is None else "", feedback)
        request = ExecutionRequest(
            repo_id=repo_id,
            task_id=task.id,
            attempt=attempt,
            base_sha=resolved_base_sha,
            prompt=prompt,
            test_command=tuple(test_command),
            worker_timeout_s=worker_timeout_s,
            test_timeout_s=tests_timeout,
            commit_message=f"worker({task.id}): {task.goal}",
        )
        if shared is not None:
            revision = (
                executor.context_revision(request)
                if isinstance(executor, ContextRevisionProvider) else resolved_base_sha
            )
            context = shared.render("worker", task, repo_id, revision, attempt=attempt)
            request = replace(request, prompt=context + prompt)
        with telemetry.span("dispatch", task_id=task.id, attempt=attempt):
            handle = executor.submit(request)
        with telemetry.span(
            "execution.wait", task_id=task.id, attempt=attempt, execution_id=handle.execution_id
        ):
            result = executor.wait(handle)
        if heartbeat is not None:
            heartbeat.raise_if_lost()
        tokens_used = tokens_from_output(result.stdout, result.stderr)
        telemetry.tokens(tokens_used)
        if budget is not None:
            budget.record(task.level, tokens_used)

        blockers = _blockers(result)
        report = Report(
            task_id=task.id,
            agent=f"worker:{task.id}",
            summary=_summarize(result),
            diff_ref=result.diff_ref,
            commit_sha=result.commit_sha,
            fencing_token=getattr(attempt_lease, "fencing_token", None),
            tests_passed=result.state == "succeeded",
            tokens_used=tokens_used,
            blockers=blockers,
        )
        if critic is not None and critic.enabled and result.changed_files is not None:
            critique = criticize(
                report,
                changed_files=list(result.changed_files),
                blocked=result.blocked_marker,
                config=critic,
            )
            if critique.warnings:
                report = report.model_copy(update={"warnings": critique.warnings})
                if runlog is not None:
                    runlog.event("critic", task_id=task.id, warnings=critique.warnings)
        status = "failed" if blockers else "review"
        publish(report, status)
        if runlog is not None:
            best_effort_side_effect(
                task.id,
                "task-end logging",
                lambda: runlog.event("task_end", task_id=task.id, status=task.status),
            )
        if shared is not None:
            best_effort_side_effect(
                task.id, "report provenance", lambda: shared.observe(task, repo_id, report)
            )
        elif memory is not None and report.summary.strip():
            best_effort_side_effect(
                task.id,
                "report indexing",
                lambda: memory.upsert(
                    report.summary,
                    source="report",
                    ref=task.id,
                    title=f"worker:{task.id}",
                ),
            )
        return report
