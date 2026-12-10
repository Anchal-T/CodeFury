"""Fenced worker publication and lease heartbeat behavior."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone

import pytest

from orchestrator.config import BudgetsConfig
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
from orchestrator.governance.budget import BudgetTracker
from orchestrator.graph.worker import run_worker_task


@dataclass(frozen=True)
class FakeLease:
    task_id: str
    attempt: int
    owner_id: str
    fencing_token: int
    lease_expires_at: datetime


class FakeAttemptStore:
    """In-memory store mirroring the PostgreSQL lease contract.

    Like ``PostgresAttemptStore``, claiming an attempt for a task with no
    persisted row raises ``KeyError``.
    """

    def __init__(self, *, deny_claim: bool = False, lose_heartbeat: bool = False):
        self.deny_claim = deny_claim
        self.lose_heartbeat = lose_heartbeat
        self.heartbeat_count = 0
        self.heartbeats_by_task: dict[str, int] = {}
        self.completed: list[tuple[FakeLease, Report, str | None]] = []
        self.saved_reports: list[Report] = []
        self.saved_tasks: list[Task] = []
        self.events: list[tuple[str, str]] = []
        self._tasks: dict[str, Task] = {}
        self._tokens_by_level: dict[int, int] = {}

    def seed_task(self, task: Task) -> None:
        """Pre-persist a task row without recording a worker save."""
        self._tasks[task.id] = task.model_copy(deep=True)

    def get_task(self, task_id: str) -> Task | None:
        stored = self._tasks.get(task_id)
        return stored.model_copy(deep=True) if stored is not None else None

    def claim_attempt(self, task_id: str, attempt: int, owner_id: str, lease_seconds: int = 30):
        self.events.append(("claim", task_id))
        if task_id not in self._tasks:
            raise KeyError(f"unknown task id: {task_id}")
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
        self.heartbeats_by_task[lease.task_id] = (
            self.heartbeats_by_task.get(lease.task_id, 0) + 1
        )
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
        self.events.append(("save_task", task.id))
        self.saved_tasks.append(task)
        self._tasks[task.id] = task.model_copy(deep=True)

    def add_token_usage(self, level: int, tokens: int) -> None:
        self._tokens_by_level[level] = self._tokens_by_level.get(level, 0) + tokens

    def total_tokens_by_level(self, level: int) -> int:
        return self._tokens_by_level.get(level, 0)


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
    task_id: str = "task-1",
    lease_seconds: int = 1,
    memory=None,
    budget=None,
):
    task = Task(
        id=task_id,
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
        budget=budget,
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
    # A fresh task is persisted once, before its first claim (PostgreSQL
    # claims require an existing task row).
    assert [saved.id for saved in store.saved_tasks] == ["task-1"]


def test_fresh_task_is_persisted_before_first_claim() -> None:
    store = FakeAttemptStore()

    _task, report = _run(store, FakeExecutor())

    assert report.tests_passed
    assert store.events[0] == ("save_task", "task-1")
    assert store.events[1] == ("claim", "task-1")
    assert store.get_task("task-1") is not None


def test_existing_task_row_is_not_overwritten_before_claim() -> None:
    store = FakeAttemptStore(deny_claim=True)
    store.seed_task(
        Task(
            id="task-1",
            parent_id=None,
            level=0,
            goal="do work",
            deliverable="result",
            status="review",
        )
    )

    with pytest.raises(AttemptAlreadyClaimedError):
        _run(store, FakeExecutor())

    assert store.saved_tasks == []
    stored = store.get_task("task-1")
    assert stored is not None
    assert stored.status == "review"


def test_duplicate_active_claim_never_publishes_a_report() -> None:
    store = FakeAttemptStore(deny_claim=True)
    store.seed_task(
        Task(
            id="task-1",
            parent_id=None,
            level=0,
            goal="do work",
            deliverable="result",
            status="in_progress",
        )
    )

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


def test_lease_renews_while_waiting_for_budget_dispatch_lock() -> None:
    """A queued worker's lease must renew during the budget-lock wait.

    With a finite token cap, ``BudgetTracker.dispatch`` holds its lock for
    the preceding worker's whole execution. If renewal only started after
    that wait, a queued claim could expire before its executor even runs.
    """
    store = FakeAttemptStore()
    budget = BudgetTracker(store, BudgetsConfig(worker_tokens=1000))  # type: ignore[arg-type]
    errors: list[BaseException] = []
    reports: dict[str, Report] = {}

    def run(task_id: str, delay: float) -> None:
        try:
            _task, report = _run(
                store,
                FakeExecutor(delay=delay),
                task_id=task_id,
                budget=budget,
            )
            reports[task_id] = report
        except BaseException as exc:  # noqa: BLE001 — surfaced by assertions below
            errors.append(exc)

    first = threading.Thread(target=run, args=("task-1", 0.9))
    first.start()
    time.sleep(0.2)  # first worker now holds the dispatch lock
    second = threading.Thread(target=run, args=("task-2", 0.0))
    second.start()
    first.join(timeout=10)
    second.join(timeout=10)

    assert not first.is_alive() and not second.is_alive()
    assert errors == []
    assert reports["task-1"].tests_passed
    assert reports["task-2"].tests_passed
    assert store.heartbeats_by_task.get("task-2", 0) >= 1
    assert {lease.task_id for lease, _r, _s in store.completed} == {"task-1", "task-2"}
