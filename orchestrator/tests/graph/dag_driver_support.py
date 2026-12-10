"""Deterministic tests for DependencyScheduleDriver.

Ordering is proven with asyncio.Event gates set by fake runners, merge
doubles, and review resolvers. The only timeouts are deadlock guards
around event waits.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest

from orchestrator.contracts import Report, Task
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.governance.retry_policy import RetryPolicy
from orchestrator.graph.dag_driver import DependencyScheduleDriver
from orchestrator.graph.dependency_scheduler import DependencyScheduler
from orchestrator.graph.worker_node import WorkerAttemptRunner
from orchestrator.memory.store import StateStore

_TIMEOUT_S = 5.0


def _sha(number: int) -> str:
    return f"{number:040x}"


INITIAL_SHA = _sha(0)


@dataclass(frozen=True, slots=True)
class RunnerCall:
    task_id: str
    attempt: int
    feedback: str
    base_sha: str | None


class FakeWorktrees:
    """In-memory merge double advancing head_sha deterministically per merge."""

    def __init__(
        self,
        *,
        merged_events: dict[str, asyncio.Event] | None = None,
        merge_hook: Callable[[str], None] | None = None,
    ) -> None:
        self.head_sha = INITIAL_SHA
        self.merge_calls: list[tuple[str, str]] = []
        self._merge_count = 0
        self._merged_events = merged_events or {}
        self._merge_hook = merge_hook

    def merge(self, worker_id: str, expected_sha: str | None = None) -> None:
        self.merge_calls.append((worker_id, expected_sha or ""))
        self._merge_count += 1
        self.head_sha = _sha(self._merge_count)
        if self._merge_hook is not None:
            self._merge_hook(worker_id)
        event = self._merged_events.get(worker_id)
        if event is not None:
            event.set()

    @property
    def merged_task_ids(self) -> list[str]:
        return [task_id for task_id, _ in self.merge_calls]


@pytest.fixture()
def store(tmp_path: Path) -> StateStore:
    state = StateStore(tmp_path / "db.sqlite")
    state.init_schema()
    yield state
    state.close()


def _make_task(task_id: str, dependencies: list[str] | None = None) -> Task:
    return Task(
        id=task_id,
        parent_id="parent",
        level=0,
        goal=f"goal for {task_id}",
        deliverable="a file",
        dependencies=list(dependencies or []),
        status="pending",
        assigned_to=None,
    )


def _passing_report(task_id: str) -> Report:
    return Report(
        task_id=task_id,
        agent=f"worker:{task_id}",
        summary="done",
        tests_passed=True,
        tokens_used=1,
        blockers=[],
        commit_sha=_sha(1000),
    )


def _failing_report(task_id: str, blocker: str = "tests failed in worktree") -> Report:
    return Report(
        task_id=task_id,
        agent=f"worker:{task_id}",
        summary="attempt failed",
        tests_passed=False,
        tokens_used=1,
        blockers=[blocker],
    )


def _store_status(store: StateStore, task_id: str) -> str:
    task = store.get_task(task_id)
    assert task is not None
    return task.status


def _save_tasks(store: StateStore, tasks: list[Task]) -> None:
    for task in tasks:
        store.save_task(task)


def _make_driver(
    scheduler: DependencyScheduler,
    runner: WorkerAttemptRunner,
    *,
    store: StateStore,
    worktrees: FakeWorktrees,
    max_worker_retries: int = 2,
    review_resolver: Callable[[str, int, bool], None] | None = None,
    dynamic_tasks: asyncio.Queue[Task | None] | None = None,
    prior_attempts: dict[str, int] | None = None,
    outstanding_attempts: dict[str, tuple[int, str]] | None = None,
    recovered_reports: dict[str, tuple[int, str, Report]] | None = None,
) -> DependencyScheduleDriver:
    return DependencyScheduleDriver(
        scheduler,
        runner,
        store=store,
        worktrees=cast(WorktreeManager, worktrees),
        retry_policy=RetryPolicy(max_worker_retries=max_worker_retries),
        base_sha_provider=lambda: worktrees.head_sha,
        review_resolver=review_resolver,
        dynamic_tasks=dynamic_tasks,
        prior_attempts=prior_attempts,
        outstanding_attempts=outstanding_attempts,
        recovered_reports=recovered_reports,
    )


async def _await_event(event: asyncio.Event) -> None:
    await asyncio.wait_for(event.wait(), timeout=_TIMEOUT_S)


async def _cancel(task: asyncio.Task[object]) -> None:
    if not task.done():
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
