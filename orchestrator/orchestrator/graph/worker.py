"""Level 0 — Worker node: one agent subprocess in an isolated git worktree.

Phase 1 pipeline (plan §9): Task → agent runs in a worktree → tests run →
Report saved to SQLite. The worker command, test command, store and worktree
manager are all injected, so the loop is unit-testable without a real LLM.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from typing import TYPE_CHECKING

from orchestrator.contracts import Report, Task
from orchestrator.execution.executor import (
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
from orchestrator.memory.store import StateStore
from orchestrator.prompts import build_worker_prompt

if TYPE_CHECKING:
    from orchestrator.config import CriticConfig
    from orchestrator.logging_setup import RunLogger
    from orchestrator.memory.vector import VectorMemory

SUMMARY_MAX_CHARS = 500


def _summarize(result: ExecutionResult) -> str:
    parts: list[str] = []
    if result.worker_timed_out:
        parts.append(f"worker timed out after {(result.worker_duration_s or 0):.0f}s")
    parts.append(
        f"worker exit={result.worker_exit_code}, tests {'passed' if result.tests_passed else 'failed'}"
    )
    worker_tail = (result.stdout or result.stderr).strip()
    if worker_tail:
        parts.append(worker_tail[:SUMMARY_MAX_CHARS])
    if not result.tests_passed and result.test_output:
        parts.append("test output tail:\n" + result.test_output[-SUMMARY_MAX_CHARS:])
    if result.error:
        parts.append(f"execution error: {result.error}")
    return "\n".join(parts)


def _blockers(result: ExecutionResult) -> list[str]:
    blockers: list[str] = []
    if result.state == "cancelled":
        blockers.append("execution cancelled before launch")
    else:
        if result.worker_timed_out:
            blockers.append("worker subprocess timed out")
        elif result.worker_exit_code is not None and result.worker_exit_code != 0:
            blockers.append(
                f"worker subprocess exited with code {result.worker_exit_code}"
            )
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
    tests_timeout: float,
    knowledge_context: str,
    feedback: str,
    budget: BudgetTracker | None,
    runlog: "RunLogger | None",
    memory: "VectorMemory | None",
    critic: "CriticConfig | None",
    base_sha: str | None = None,
) -> Report:
    task.status = "in_progress"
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
            tests_timeout=tests_timeout,
            knowledge_context=knowledge_context,
            feedback=feedback,
            budget=budget,
            runlog=runlog,
            memory=memory,
            critic=critic,
            base_sha=base_sha,
        )
    except ExecutionOutcomeUnknownError:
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
        store.save_report(report)
        task.status = "failed"
        store.save_task(task)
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
    tests_timeout: float,
    knowledge_context: str = "",
    feedback: str = "",
    budget: BudgetTracker | None = None,
    runlog: "RunLogger | None" = None,
    memory: "VectorMemory | None" = None,
    critic: "CriticConfig | None" = None,
    base_sha: str | None = None,
) -> Report:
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
            store.save_report(report)
            task.status = "failed"
            store.save_task(task)
            if runlog is not None:
                runlog.event("task_end", task_id=task.id, status=task.status)
            return report

        prompt = build_worker_prompt(task, knowledge_context, feedback)
        resolved_base_sha = base_sha if base_sha is not None else base_sha_provider()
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
        result = executor.wait(executor.submit(request))
        tokens_used = tokens_from_output(result.stdout, result.stderr)
        if budget is not None:
            budget.record(task.level, tokens_used)

        blockers = _blockers(result)
        report = Report(
            task_id=task.id,
            agent=f"worker:{task.id}",
            summary=_summarize(result),
            diff_ref=result.diff_ref,
            commit_sha=result.commit_sha,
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
        store.save_report(report)
        task.status = "failed" if blockers else "review"
        store.save_task(task)
        if runlog is not None:
            runlog.event("task_end", task_id=task.id, status=task.status)
        if memory is not None and report.summary.strip():
            memory.upsert(
                report.summary,
                source="report",
                ref=task.id,
                title=f"worker:{task.id}",
            )
        return report
