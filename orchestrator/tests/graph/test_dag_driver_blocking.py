"""Blocking and dedupe tests for DependencyScheduleDriver.

Failed/unknown prerequisites block dependents; duplicate completions accepted once.
"""

from __future__ import annotations

import asyncio
from collections import Counter

from dag_driver_support import (
    _TIMEOUT_S,
    _sha,
    INITIAL_SHA,
    RunnerCall,
    FakeWorktrees,
    store,
    _make_task,
    _passing_report,
    _failing_report,
    _store_status,
    _save_tasks,
    _make_driver,
)
from orchestrator.contracts import Report, Task
from orchestrator.execution.executor import ExecutionOutcomeUnknownError
from orchestrator.graph.dependency_scheduler import (
    DependencyScheduler,
    TaskScheduleStatus,
)
from orchestrator.memory.store import StateStore


def test_failed_prerequisite_blocks_transitive_dependents_without_dispatch(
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
            if task.id == "A":
                return _failing_report(task.id)
            return _passing_report(task.id)

        tasks = [
            _make_task("A"),
            _make_task("B"),
            _make_task("C", ["A"]),
            _make_task("D", ["C"]),
        ]
        _save_tasks(store, tasks)
        driver = _make_driver(
            DependencyScheduler(tasks),
            runner,
            store=store,
            worktrees=fake,
            max_worker_retries=1,
        )
        result = await asyncio.wait_for(driver.run(), timeout=_TIMEOUT_S)

        assert Counter(call.task_id for call in calls) == {"A": 2, "B": 1}
        assert [call.attempt for call in calls if call.task_id == "A"] == [1, 2]
        assert "C" not in result.dispatched
        assert "D" not in result.dispatched
        assert result.failed == ["A"]
        assert set(result.blocked) == {"C", "D"}
        assert result.merged == ["B"]
        assert fake.merged_task_ids == ["B"]
        assert any(b.startswith("dependency blocked") for b in result.blockers)
        assert any("dependency blocked" in b for b in result.blockers)
        assert all(not b.startswith("merge conflict") for b in result.blockers)
        assert _store_status(store, "A") == "failed"
        assert _store_status(store, "B") == "done"
        assert _store_status(store, "C") == "failed"
        assert _store_status(store, "D") == "failed"

    asyncio.run(scenario())


def test_unknown_outcome_blocks_dependents_without_review_resolver(
    store: StateStore,
) -> None:
    async def scenario() -> None:
        fake = FakeWorktrees()
        calls: list[RunnerCall] = []
        resolver_calls: list[tuple[str, int, bool]] = []

        async def runner(
            task: Task,
            *,
            attempt: int = 1,
            feedback: str = "",
            base_sha: str | None = None,
        ) -> Report:
            calls.append(RunnerCall(task.id, attempt, feedback, base_sha))
            if task.id == "A":
                raise ExecutionOutcomeUnknownError(None, "remote outcome unknown")
            return _passing_report(task.id)

        tasks = [_make_task("A"), _make_task("B"), _make_task("C", ["A"])]
        _save_tasks(store, tasks)
        driver = _make_driver(
            DependencyScheduler(tasks),
            runner,
            store=store,
            worktrees=fake,
            review_resolver=lambda tid, att, retry: resolver_calls.append(
                (tid, att, retry)
            ),
        )
        result = await asyncio.wait_for(driver.run(), timeout=_TIMEOUT_S)

        assert Counter(call.task_id for call in calls) == {"A": 1, "B": 1}
        assert "C" not in result.dispatched
        assert result.unknown == ["A"]
        assert result.blocked == ["C"]
        assert result.merged == ["B"]
        assert fake.merged_task_ids == ["B"]
        assert all(tid != "A" for tid, _, _ in resolver_calls)
        assert _store_status(store, "A") == "failed"
        assert _store_status(store, "C") == "failed"

    asyncio.run(scenario())


def test_duplicate_report_completion_is_accepted_once(store: StateStore) -> None:
    fake = FakeWorktrees()
    resolver_calls: list[tuple[str, int, bool]] = []
    tasks = [_make_task("A"), _make_task("C", ["A"])]
    _save_tasks(store, tasks)
    scheduler = DependencyScheduler(tasks)

    async def runner(
        task: Task,
        *,
        attempt: int = 1,
        feedback: str = "",
        base_sha: str | None = None,
    ) -> Report:
        return _passing_report(task.id)

    driver = _make_driver(
        scheduler,
        runner,
        store=store,
        worktrees=fake,
        review_resolver=lambda tid, att, retry: resolver_calls.append(
            (tid, att, retry)
        ),
    )
    assert scheduler.mark_dispatched("A", 1, INITIAL_SHA)
    report = _passing_report("A")
    first = driver.handle_report_completion(tasks[0], 1, report)
    second = driver.handle_report_completion(tasks[0], 1, report)

    assert first.accepted
    assert first.newly_ready == ("C",)
    assert not second.accepted
    assert second.newly_ready == ()
    assert fake.merge_calls == [("A", _sha(1000))]
    assert resolver_calls == [("A", 1, False)]
    assert [task.id for task in scheduler.ready()] == ["C"]
    assert _store_status(store, "A") == "done"


def test_duplicate_unknown_completion_is_accepted_once(store: StateStore) -> None:
    fake = FakeWorktrees()
    resolver_calls: list[tuple[str, int, bool]] = []
    tasks = [_make_task("A"), _make_task("C", ["A"])]
    _save_tasks(store, tasks)
    scheduler = DependencyScheduler(tasks)

    async def runner(
        task: Task,
        *,
        attempt: int = 1,
        feedback: str = "",
        base_sha: str | None = None,
    ) -> Report:
        return _passing_report(task.id)

    driver = _make_driver(
        scheduler,
        runner,
        store=store,
        worktrees=fake,
        review_resolver=lambda tid, att, retry: resolver_calls.append(
            (tid, att, retry)
        ),
    )
    assert scheduler.mark_dispatched("A", 1, INITIAL_SHA)
    first = driver.handle_unknown_completion(tasks[0], 1)
    second = driver.handle_unknown_completion(tasks[0], 1)

    assert first.accepted
    assert first.newly_blocked == ("C",)
    assert not second.accepted
    assert second.newly_blocked == ()
    assert scheduler.status("A") is TaskScheduleStatus.UNKNOWN
    assert scheduler.status("C") is TaskScheduleStatus.BLOCKED
    assert fake.merge_calls == []
    assert resolver_calls == []
    assert _store_status(store, "A") == "failed"
    assert _store_status(store, "C") == "failed"


def test_preexisting_dispatch_row_prevents_duplicate_attempt_one(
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

        tasks = [_make_task("A")]
        _save_tasks(store, tasks)
        scheduler = DependencyScheduler(tasks)
        assert store.record_dispatch_attempt("A", 1, _sha(77))
        driver = _make_driver(
            scheduler, runner, store=store, worktrees=fake
        )
        stalled = False
        try:
            await asyncio.wait_for(driver.run(), timeout=_TIMEOUT_S)
        except RuntimeError as exc:
            stalled = "stalled" in str(exc)
        assert stalled
        assert calls == []
        assert scheduler.status("A") is TaskScheduleStatus.PENDING
        dispatch_events = [
            event
            for event in store.schedule_events_for_tasks(["A"])
            if event["event_type"] == "dispatch"
        ]
        assert dispatch_events == [
            {
                "task_id": "A",
                "attempt": 1,
                "event_type": "dispatch",
                "outcome": None,
                "base_sha": _sha(77),
            }
        ]

    asyncio.run(scenario())


def test_completion_for_never_dispatched_task_is_rejected(
    store: StateStore,
) -> None:
    fake = FakeWorktrees()
    tasks = [_make_task("A")]
    _save_tasks(store, tasks)

    async def runner(
        task: Task,
        *,
        attempt: int = 1,
        feedback: str = "",
        base_sha: str | None = None,
    ) -> Report:
        return _passing_report(task.id)

    driver = _make_driver(
        DependencyScheduler(tasks), runner, store=store, worktrees=fake
    )
    report_result = driver.handle_report_completion(
        tasks[0], 1, _passing_report("A")
    )
    unknown_result = driver.handle_unknown_completion(tasks[0], 1)

    assert not report_result.accepted
    assert not unknown_result.accepted
    assert fake.merge_calls == []
    assert store.schedule_events_for_tasks(["A"]) == []
    assert _store_status(store, "A") == "pending"
