"""Recovery tests for DependencyScheduleDriver.

Prior, outstanding, and recovered attempts resume without rerunning workers.
"""

from __future__ import annotations

import asyncio

from dag_driver_support import (
    _TIMEOUT_S,
    _sha,
    RunnerCall,
    FakeWorktrees,
    store,
    _make_task,
    _passing_report,
    _failing_report,
    _save_tasks,
    _make_driver,
)
from orchestrator.contracts import Report, Task
from orchestrator.graph.dependency_scheduler import DependencyScheduler
from orchestrator.memory.store import StateStore


def test_prior_attempts_dispatches_as_next_attempt(store: StateStore) -> None:
    async def scenario() -> None:
        fake = FakeWorktrees()
        calls: list[RunnerCall] = []

        async def runner(
            task: Task,
            *,
            attempt: int = 1,
            feedback: str = "",
            base_sha: str | None = None,
        ) -> Report:
            calls.append(RunnerCall(task.id, attempt, feedback, base_sha))
            return _passing_report(task.id)

        tasks = [_make_task("A")]
        _save_tasks(store, tasks)
        driver = _make_driver(
            DependencyScheduler(tasks),
            runner,
            store=store,
            worktrees=fake,
            prior_attempts={"A": 1},
        )
        result = await asyncio.wait_for(driver.run(), timeout=_TIMEOUT_S)

        assert [call.attempt for call in calls] == [2]
        assert result.attempts == {"A": 2}
        assert result.merged == ["A"]

    asyncio.run(scenario())


def test_already_terminal_scheduler_returns_seeded_merged(
    store: StateStore,
) -> None:
    async def scenario() -> None:
        fake = FakeWorktrees()
        calls: list[RunnerCall] = []

        async def runner(
            task: Task,
            *,
            attempt: int = 1,
            feedback: str = "",
            base_sha: str | None = None,
        ) -> Report:
            calls.append(RunnerCall(task.id, attempt, feedback, base_sha))
            return _passing_report(task.id)

        scheduler = DependencyScheduler(
            [], already_merged=["seed-1", "seed-2"]
        )
        driver = _make_driver(
            scheduler, runner, store=store, worktrees=fake
        )
        result = await asyncio.wait_for(driver.run(), timeout=_TIMEOUT_S)

        assert calls == []
        assert fake.merge_calls == []
        assert result.tasks == []
        assert result.dispatched == []
        assert result.merged == ["seed-1", "seed-2"]
        assert result.blockers == []

    asyncio.run(scenario())


def test_outstanding_attempt_without_report_reexecutes_same_attempt(
    store: StateStore,
) -> None:
    """Crash after dispatch, before any report: same attempt, pinned base."""
    async def scenario() -> None:
        fake = FakeWorktrees()
        calls: list[RunnerCall] = []
        pinned_sha = _sha(77)

        async def runner(
            task: Task,
            *,
            attempt: int = 1,
            feedback: str = "",
            base_sha: str | None = None,
        ) -> Report:
            calls.append(RunnerCall(task.id, attempt, feedback, base_sha))
            return _passing_report(task.id)

        tasks = [_make_task("A")]
        _save_tasks(store, tasks)
        assert store.record_dispatch_attempt("A", 1, pinned_sha)
        driver = _make_driver(
            DependencyScheduler(tasks),
            runner,
            store=store,
            worktrees=fake,
            prior_attempts={"A": 1},
            outstanding_attempts={"A": (1, pinned_sha)},
        )
        result = await asyncio.wait_for(driver.run(), timeout=_TIMEOUT_S)

        assert calls == [RunnerCall("A", 1, "", pinned_sha)]
        assert result.attempts == {"A": 1}
        assert result.merged == ["A"]

    asyncio.run(scenario())


def test_recovered_report_is_reviewed_without_rerunning_worker(
    store: StateStore,
) -> None:
    """Crash after worker persisted its report, before manager review."""
    async def scenario() -> None:
        fake = FakeWorktrees()
        calls: list[RunnerCall] = []
        pinned_sha = _sha(77)
        report = _passing_report("A")

        async def runner(
            task: Task,
            *,
            attempt: int = 1,
            feedback: str = "",
            base_sha: str | None = None,
        ) -> Report:
            calls.append(RunnerCall(task.id, attempt, feedback, base_sha))
            return _passing_report(task.id)

        tasks = [_make_task("A"), _make_task("C", ["A"])]
        _save_tasks(store, tasks)
        assert store.record_dispatch_attempt("A", 1, pinned_sha)
        store.save_report(report)
        driver = _make_driver(
            DependencyScheduler(tasks),
            runner,
            store=store,
            worktrees=fake,
            prior_attempts={"A": 1},
            recovered_reports={"A": (1, pinned_sha, report)},
        )
        result = await asyncio.wait_for(driver.run(), timeout=_TIMEOUT_S)

        assert [call.task_id for call in calls] == ["C"]
        assert fake.merge_calls == [("A", report.commit_sha), ("C", _sha(1000))]
        assert result.merged == ["A", "C"]
        outcomes = {
            (e["event_type"], e["outcome"])
            for e in store.schedule_events_for_tasks(["A"])
        }
        assert ("completion", "merged") in outcomes

    asyncio.run(scenario())


def test_recovered_failing_report_retries_as_next_attempt(
    store: StateStore,
) -> None:
    """A persisted failing report is reviewed (retry), never skipped."""
    async def scenario() -> None:
        fake = FakeWorktrees()
        calls: list[RunnerCall] = []
        pinned_sha = _sha(77)

        async def runner(
            task: Task,
            *,
            attempt: int = 1,
            feedback: str = "",
            base_sha: str | None = None,
        ) -> Report:
            calls.append(RunnerCall(task.id, attempt, feedback, base_sha))
            return _passing_report(task.id)

        tasks = [_make_task("A"), _make_task("C", ["A"])]
        _save_tasks(store, tasks)
        assert store.record_dispatch_attempt("A", 1, pinned_sha)
        store.save_report(_failing_report("A"))
        driver = _make_driver(
            DependencyScheduler(tasks),
            runner,
            store=store,
            worktrees=fake,
            prior_attempts={"A": 1},
            recovered_reports={"A": (1, pinned_sha, _failing_report("A"))},
        )
        result = await asyncio.wait_for(driver.run(), timeout=_TIMEOUT_S)

        assert [(c.task_id, c.attempt) for c in calls] == [("A", 2), ("C", 1)]
        assert "Previous attempt feedback" in calls[0].feedback
        assert result.merged == ["A", "C"]
        assert result.blocked == []

    asyncio.run(scenario())
