"""Level 1 — Manager (plan §2, §9 Phase 2): reviews worker Reports, gates
merges, and applies retry caps. The LangGraph node wrapper that drives this
lives in build_graph; the review logic is kept pure and injectable.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from orchestrator import telemetry
from orchestrator.contracts import Report, Task
from orchestrator.execution.attempt_heartbeat import AttemptLeaseLostError
from orchestrator.execution.merge_errors import MergeConflictError
from orchestrator.execution.repository_service import RepositoryService
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.governance.budget import BUDGET_EXHAUSTED_PREFIX
from orchestrator.governance.retry_policy import RetryPolicy
from orchestrator.graph.feedback import build_feedback
from orchestrator.graph.merge_gate import conflict_blocker, require_reviewed_tip
from orchestrator.graph.outcome_recorder import (
    IntegrationGate,
    OutcomeRecorder,
    RecordRequest,
)
from orchestrator.graph.worker_attempt_leases import record_publication
from orchestrator.memory.store import StateStore

if TYPE_CHECKING:
    from orchestrator.config import CriticConfig
    from orchestrator.logging_setup import RunLogger
    from orchestrator.memory.vector import VectorMemory


@dataclass
class ReviewDecision:
    """Outcome of reviewing all worker reports for one manager round."""

    merged: list[str] = field(default_factory=list)  # worker task ids merged
    retry: list[dict] = field(default_factory=list)  # worker task dicts to re-dispatch
    failed: list[str] = field(default_factory=list)  # worker task ids failed for good
    blocked: list[str] = field(default_factory=list)  # worker task ids blocked
    blockers: list[str] = field(default_factory=list)  # aggregate blockers
    all_done: bool = False  # every task merged or failed


@dataclass(frozen=True, slots=True)
class SingleReviewOutcome:
    """Outcome of reviewing one worker report."""

    status: Literal["merged", "retry", "failed"]
    task_id: str
    blockers: tuple[str, ...] = ()
    retry_payload: dict[str, Any] | None = None
    feedback: str = ""


def _review_passing_report(
    *,
    task: Task,
    report: Report,
    attempt: int,
    worktrees: WorktreeManager,
    store: StateStore,
    runlog: "RunLogger | None",
    resolve: Callable[..., None],
    integration: IntegrationGate | None,
) -> SingleReviewOutcome:
    try:
        with telemetry.span("manager.merge", task_id=task.id):
            RepositoryService(worktrees, store).publish(
                task.id, report, attempt or 1, integration=integration
            )
    except AttemptLeaseLostError:
        raise  # Do not resolve another owner's review.
    except MergeConflictError as exc:
        telemetry.merged("conflict")
        blocker = conflict_blocker(task.id, exc.conflicted_files)
        resolve()
        return SingleReviewOutcome(
            status="failed", task_id=task.id, blockers=(blocker,)
        )
    except RuntimeError as exc:
        telemetry.merged("error")
        # A moved branch tip or a git failure: no merge happened, so the
        # Manager still owes a decision. Fail the task without retrying.
        blocker = f"merge failed for {task.id}: {exc}"
        resolve()
        return SingleReviewOutcome(
            status="failed", task_id=task.id, blockers=(blocker,)
        )
    else:
        telemetry.merged("merged")
        record_publication(store, worktrees, report)
        resolve()
        if runlog is not None:
            runlog.event("merge", task_id=task.id)
        return SingleReviewOutcome(status="merged", task_id=task.id)


def _review_failing_report(
    *,
    task: Task,
    report: Report,
    attempt: int,
    retry_policy: RetryPolicy,
    store: StateStore,
    runlog: "RunLogger | None",
    resolve: Callable[..., None],
) -> SingleReviewOutcome:
    if any(b.startswith(BUDGET_EXHAUSTED_PREFIX) for b in report.blockers):
        # The level is out of tokens: a retry would bounce off the gate
        # instantly. Fail for good and surface the budget blocker.
        store.set_task_status(task.id, "failed")
        resolve()
        return SingleReviewOutcome(
            status="failed", task_id=task.id, blockers=tuple(report.blockers)
        )
    if retry_policy.can_retry(task.id, attempt):
        task.status = "pending"
        store.save_task(task)
        feedback = build_feedback(report)
        retry_payload = {**task.model_dump(), "feedback": feedback}
        resolve(retry=True)
        if runlog is not None:
            runlog.event(
                "retry",
                task_id=task.id,
                attempt=attempt + 1,
                with_feedback=bool(feedback),
            )
        return SingleReviewOutcome(
            status="retry",
            task_id=task.id,
            retry_payload=retry_payload,
            feedback=feedback,
        )
    blocker = f"worker {task.id} exhausted retries"
    store.set_task_status(task.id, "failed")
    resolve()
    return SingleReviewOutcome(status="failed", task_id=task.id, blockers=(blocker,))


def review_single_report(
    *,
    task: Task,
    report: Report,
    attempt: int,
    worktrees: WorktreeManager,
    retry_policy: RetryPolicy,
    store: StateStore,
    runlog: "RunLogger | None" = None,
    critic: "CriticConfig | None" = None,
    review_resolver: Callable[[str, int, bool], None] | None = None,
    integration: IntegrationGate | None = None,
) -> SingleReviewOutcome:
    """Review one worker report and apply the merge/retry/fail decision."""

    def resolve(*, retry: bool = False) -> None:
        if review_resolver is not None:
            # Attempts are numbered from 1; 0 means the caller had no count.
            review_resolver(task.id, attempt or 1, retry)

    if critic is not None and critic.strict and report.warnings:
        report = report.model_copy(
            update={"blockers": [*report.blockers, *report.warnings]}
        )
    report = require_reviewed_tip(report)
    if report.tests_passed and not report.blockers and report.commit_sha is not None:
        return _review_passing_report(
            task=task,
            report=report,
            attempt=attempt,
            worktrees=worktrees,
            store=store,
            runlog=runlog,
            resolve=resolve,
            integration=integration,
        )
    return _review_failing_report(
        task=task,
        report=report,
        attempt=attempt,
        retry_policy=retry_policy,
        store=store,
        runlog=runlog,
        resolve=resolve,
    )


def review_reports(
    *,
    reports: list[Report],
    worker_tasks: list[Task],
    attempts: dict[str, int],
    worktrees: WorktreeManager,
    retry_policy: RetryPolicy,
    store: StateStore,
    runlog: "RunLogger | None" = None,
    critic: "CriticConfig | None" = None,
    review_resolver: Callable[[str, int, bool], None] | None = None,
    integration: IntegrationGate | None = None,
) -> ReviewDecision:
    """Review the latest report per worker task and act on it.

    pass + no blockers → merge the worker branch (--no-ff) and mark done;
    a merge that conflicts fails the task without retry (conflict resolution
    is Domain Lead territory, Phase 3); anything failed within budget goes
    back to pending for another dispatch; past the cap it fails for good.
    ``runlog`` receives merge/retry events (Phase 6). ``critic`` (Phase 11)
    carries the critic policy: in strict mode the Report's critic warnings
    are promoted to blockers, so a tampering-looking report routes into the
    Phase 10 retry-with-feedback path instead of merging.
    """
    decision = ReviewDecision()
    latest_by_task = {report.task_id: report for report in reports}
    for task in worker_tasks:
        report = latest_by_task.get(task.id)
        if report is None:
            continue  # still running, nothing to review yet

        outcome = review_single_report(
            task=task,
            report=report,
            attempt=attempts.get(task.id, 0),
            worktrees=worktrees,
            retry_policy=retry_policy,
            store=store,
            runlog=runlog,
            critic=critic,
            review_resolver=review_resolver,
            integration=integration,
        )
        if outcome.status == "merged":
            decision.merged.append(outcome.task_id)
        elif outcome.status == "retry":
            if outcome.retry_payload is not None:
                decision.retry.append(outcome.retry_payload)
        else:
            decision.failed.append(outcome.task_id)
        decision.blockers.extend(outcome.blockers)

    resolved = (
        set(decision.merged) | set(decision.failed) | {t["id"] for t in decision.retry}
    )
    decision.all_done = (
        resolved == {task.id for task in worker_tasks} and not decision.retry
    )
    return decision


def finalize_parent(
    *,
    parent: Task,
    decision: ReviewDecision,
    reports: list[Report],
    store: StateStore,
    repo_root: Path | None = None,
    test_command: list[str] | None = None,
    runlog: "RunLogger | None" = None,
    memory: "VectorMemory | None" = None,
) -> Report:
    """Persist the parent task's final status and its aggregate Report.

    When repo_root and test_command are provided and the merged outcome is
    otherwise OK, the integration gate runs once against the assembled repo
    root (see OutcomeRecorder).
    """
    recorder = OutcomeRecorder(
        store,
        agent_role="manager",
        integration=(
            IntegrationGate(repo_root=repo_root, test_command=test_command)
            if repo_root is not None and test_command is not None
            else None
        ),
        runlog=runlog,
        memory=memory,
    )
    summary = (
        f"{len(decision.merged)} merged, {len(decision.failed)} failed, "
        f"{len(decision.retry)} retrying"
    )
    if decision.blocked:
        summary += f", {len(decision.blocked)} blocked"
    return recorder.record(
        parent,
        RecordRequest(
            ok=(
                decision.all_done
                and not decision.failed
                and not decision.blocked
                and not decision.blockers
            ),
            blockers=list(decision.blockers),
            summary=summary,
            tokens_used=sum(r.tokens_used for r in reports),
        ),
    )
