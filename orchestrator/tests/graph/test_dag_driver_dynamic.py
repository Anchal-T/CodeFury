"""Dynamic/retry tests for DependencyScheduleDriver.

Retry feedback keeps dependents pending; mid-run dynamic insertion is drained.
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
    _store_status,
    _save_tasks,
    _make_driver,
    _await_event,
    _cancel,
)
from orchestrator.contracts import Report, Task
from orchestrator.graph.dependency_scheduler import (
    DependencyScheduler,
    TaskScheduleStatus,
)
from orchestrator.memory.store import StateStore


def test_retry_keeps_dependent_pending_and_injects_feedback(
    store: StateStore,
) -> None:
    async def scenario() -> None:
        attempt_two_started = asyncio.Event()
        attempt_two_release = asyncio.Event()
        fake = FakeWorktrees()
        calls: list[RunnerCall] = []
        c_status_during_retry: list[TaskScheduleStatus] = []
        blocked_during_retry: list[list[str]] = []

        async def runner(
            task: Task,
            *,
            attempt: int = 1,
            feedback: str = "",
            base_sha: str | None = None,
        ) -> Report:
            calls.append(RunnerCall(task.id, attempt, feedback, base_sha))
            if task.id == "A" and attempt == 1:
                return _failing_report(task.id, "tests failed in worktree: alpha")
            if task.id == "A" and attempt == 2:
                c_status_during_retry.append(scheduler.status("C"))
                blocked_during_retry.append(list(scheduler.blocked_ids))
                attempt_two_started.set()
                await attempt_two_release.wait()
            return _passing_report(task.id)

        tasks = [_make_task("A"), _make_task("C", ["A"])]
        _save_tasks(store, tasks)
        scheduler = DependencyScheduler(tasks)
        driver = _make_driver(
            scheduler, runner, store=store, worktrees=fake
        )
        run_task = asyncio.create_task(driver.run())
        try:
            await _await_event(attempt_two_started)
            assert c_status_during_retry == [TaskScheduleStatus.PENDING]
            assert blocked_during_retry == [[]]
            assert [call.task_id for call in calls] == ["A", "A"]
            assert _store_status(store, "C") == "pending"
            attempt_two_release.set()
            result = await asyncio.wait_for(run_task, timeout=_TIMEOUT_S)
        finally:
            await _cancel(run_task)

        attempt_two = next(
            call for call in calls if call.task_id == "A" and call.attempt == 2
        )
        assert "Previous attempt feedback" in attempt_two.feedback
        assert "alpha" in attempt_two.feedback
        assert [(call.task_id, call.attempt) for call in calls] == [
            ("A", 1),
            ("A", 2),
            ("C", 1),
        ]
        assert fake.merged_task_ids == ["A", "C"]
        assert set(result.merged) == {"A", "C"}
        assert result.blocked == []

    asyncio.run(scenario())


def test_dynamic_insertion_valid_invalid_and_blocked_mid_run(
    store: StateStore,
) -> None:
    async def scenario() -> None:
        b_started = asyncio.Event()
        b_release = asyncio.Event()
        x_terminal = asyncio.Event()
        merged_events = {tid: asyncio.Event() for tid in ("A", "B", "E")}
        fake = FakeWorktrees(merged_events=merged_events)
        calls: list[RunnerCall] = []
        resolver_calls: list[tuple[str, int, bool]] = []

        def resolver(task_id: str, attempt: int, retry: bool) -> None:
            resolver_calls.append((task_id, attempt, retry))
            if task_id == "X" and not retry:
                x_terminal.set()

        async def runner(
            task: Task,
            *,
            attempt: int = 1,
            feedback: str = "",
            base_sha: str | None = None,
        ) -> Report:
            calls.append(RunnerCall(task.id, attempt, feedback, base_sha))
            if task.id == "B":
                b_started.set()
                await b_release.wait()
                return _passing_report(task.id)
            if task.id == "X":
                return _failing_report(task.id)
            return _passing_report(task.id)

        tasks = [_make_task("A"), _make_task("B"), _make_task("X")]
        _save_tasks(store, tasks)
        dynamic_tasks: asyncio.Queue[Task | None] = asyncio.Queue()
        driver = _make_driver(
            DependencyScheduler(tasks),
            runner,
            store=store,
            worktrees=fake,
            max_worker_retries=0,
            review_resolver=resolver,
            dynamic_tasks=dynamic_tasks,
        )
        run_task = asyncio.create_task(driver.run())
        try:
            await _await_event(b_started)
            await _await_event(merged_events["A"])
            await _await_event(x_terminal)
            assert fake.head_sha == _sha(1)
            assert not merged_events["B"].is_set()
            dynamic_tasks.put_nowait(_make_task("E", ["A"]))
            dynamic_tasks.put_nowait(_make_task("G", ["MISSING"]))
            dynamic_tasks.put_nowait(_make_task("A"))
            dynamic_tasks.put_nowait(_make_task("F", ["X"]))
            await _await_event(merged_events["E"])
            assert not merged_events["B"].is_set()
            assert fake.merged_task_ids == ["A", "E"]
            assert "F" not in {call.task_id for call in calls}
            assert "G" not in {call.task_id for call in calls}
            assert _store_status(store, "F") == "failed"
            b_release.set()
            result = await asyncio.wait_for(run_task, timeout=_TIMEOUT_S)
        finally:
            await _cancel(run_task)

        e_call = next(call for call in calls if call.task_id == "E")
        assert e_call.base_sha == _sha(1)
        assert set(result.merged) == {"A", "B", "E"}
        assert fake.merged_task_ids == ["A", "E", "B"]
        assert result.failed == ["X"]
        assert result.blocked == ["F"]
        assert "F" not in {call.task_id for call in calls}
        assert "G" not in {task.id for task in result.tasks}
        assert store.get_task("G") is None
        assert any(
            "dynamic task insertion rejected (G)" in blocker
            for blocker in result.blockers
        )
        assert any(
            "dynamic task insertion rejected (A)" in blocker
            for blocker in result.blockers
        )
        assert any(
            blocker.startswith("dependency blocked")
            and "F" in blocker
            for blocker in result.blockers
        )
        assert _store_status(store, "A") == "done"
        assert _store_status(store, "F") == "failed"

    asyncio.run(scenario())


def test_dynamic_task_queued_as_last_worker_completes_is_drained(
    store: StateStore,
) -> None:
    async def scenario() -> None:
        dynamic_tasks: asyncio.Queue[Task | None] = asyncio.Queue()
        calls: list[RunnerCall] = []

        def queue_tail(worker_id: str) -> None:
            if worker_id == "A":
                dynamic_tasks.put_nowait(_make_task("Z", ["A"]))

        fake = FakeWorktrees(merge_hook=queue_tail)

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
            dynamic_tasks=dynamic_tasks,
        )
        result = await asyncio.wait_for(driver.run(), timeout=_TIMEOUT_S)

        assert [call.task_id for call in calls] == ["A", "Z"]
        assert result.merged == ["A", "Z"]
        assert fake.merged_task_ids == ["A", "Z"]
        assert "Z" in result.dispatched
        assert _store_status(store, "Z") == "done"

    asyncio.run(scenario())
