"""Fenced worker publication and lease heartbeat behavior."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone

import pytest

from orchestrator.contracts import Report, Task
from orchestrator.execution.attempt_heartbeat import (
    AttemptAlreadyClaimedError,
    AttemptLeaseLostError,
)
from orchestrator.execution.executor import (
    ExecutionHandle,
    ExecutionOutcomeUnknownError,
    ExecutionResult,
)
from orchestrator.graph.worker import run_worker_task


@dataclass(frozen=True)
class FakeLease:
    task_id: str
    attempt: int
    owner_id: str
    fencing_token: int
    lease_expires_at: datetime


class FakeAttemptStore:
    def __init__(self, *, deny_claim: bool = False, lose_heartbeat: bool = False):
        self.deny_claim = deny_claim
        self.lose_heartbeat = lose_heartbeat
        self.heartbeat_count = 0
        self.completed: list[tuple[FakeLease, Report, str | None]] = []
        self.saved_reports: list[Report] = []
        self.saved_tasks: list[Task] = []

    def claim_attempt(self, task_id: str, attempt: int, owner_id: str, lease_seconds: int = 30):
        if self.deny_claim:
            return None
        return FakeLease(
            task_id,
            attempt,
            owner_id,
            7,
            datetime.now(timezone.utc) + timedelta(seconds=lease_seconds),
        )

    def heartbeat_attempt(self, lease: FakeLease, lease_seconds: int = 30):
        self.heartbeat_count += 1
        if self.lose_heartbeat:
            return None
        return replace(
            lease,
            lease_expires_at=datetime.now(timezone.utc)
            + timedelta(seconds=lease_seconds),
        )

    def complete_attempt(self, lease: FakeLease, report: Report, task_status: str | None = None):
        self.completed.append((lease, report, task_status))
        return True

    def save_report(self, report: Report) -> None:
        self.saved_reports.append(report)

    def save_task(self, task: Task) -> None:
        self.saved_tasks.append(task)


class FakeExecutor:
    def __init__(self, *, delay: float = 0, unknown: bool = False):
        self.delay = delay
        self.unknown = unknown

    def submit(self, _request):
        return ExecutionHandle("exec-1")

    def wait(self, handle):
        if self.delay:
            time.sleep(self.delay)
        if self.unknown:
            raise ExecutionOutcomeUnknownError(handle, "remote outcome unknown")
        return ExecutionResult(
            execution_id=handle.execution_id,
            state="succeeded",
            worker_exit_code=0,
            test_exit_code=0,
            worker_timed_out=False,
            test_timed_out=False,
            worker_duration_s=0,
            tests_passed=True,
            blocked_marker=False,
            stdout="",
            stderr="",
            test_output="",
            diff_ref="diff",
            commit_sha="abc123",
        )


def _run(
    store: FakeAttemptStore,
    executor: FakeExecutor,
    *,
    lease_seconds: int = 1,
    memory=None,
):
    task = Task(
        id="task-1",
        parent_id=None,
        level=0,
        goal="do work",
        deliverable="result",
        status="pending",
    )
    report = run_worker_task(
        task,
        store=store,  # type: ignore[arg-type]
        executor=executor,  # type: ignore[arg-type]
        repo_id="repo-1",
        base_sha_provider=lambda: "base",
        worker_timeout_s=10,
        test_command=[],
        memory=memory,
        attempt_lease_seconds=lease_seconds,
    )
    return task, report


def test_worker_heartbeats_and_publishes_using_refreshed_lease() -> None:
    store = FakeAttemptStore()
    task, report = _run(store, FakeExecutor(delay=0.45))

    assert store.heartbeat_count >= 1
    lease, saved, status = store.completed[0]
    assert lease.lease_expires_at > datetime.now(timezone.utc)
    assert saved == report
    assert status == "review"
    assert task.status == "review"
    assert store.saved_reports == []
    assert store.saved_tasks == []


def test_duplicate_active_claim_never_publishes_a_report() -> None:
    store = FakeAttemptStore(deny_claim=True)

    with pytest.raises(AttemptAlreadyClaimedError):
        _run(store, FakeExecutor())

    assert store.completed == []
    assert store.saved_reports == []
    assert store.saved_tasks == []


def test_worker_does_not_publish_after_heartbeat_loses_lease() -> None:
    store = FakeAttemptStore(lose_heartbeat=True)

    with pytest.raises(AttemptLeaseLostError):
        _run(store, FakeExecutor(delay=0.45))

    assert store.completed == []
    assert store.saved_reports == []


def test_unknown_execution_outcome_leaves_lease_for_expiry() -> None:
    store = FakeAttemptStore()

    with pytest.raises(ExecutionOutcomeUnknownError):
        _run(store, FakeExecutor(unknown=True))

    assert store.completed == []
    assert store.saved_reports == []


def test_memory_index_failure_does_not_rewrite_completed_attempt() -> None:
    class FailingMemory:
        def upsert(self, *_args, **_kwargs):
            raise OSError("index unavailable")

    store = FakeAttemptStore()
    _task, report = _run(store, FakeExecutor(), memory=FailingMemory())

    assert len(store.completed) == 1
    assert store.completed[0][1] == report
    assert store.completed[0][2] == "review"
