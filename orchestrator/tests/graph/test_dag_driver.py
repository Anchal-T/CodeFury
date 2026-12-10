"""Ordering tests for DependencyScheduleDriver.

Dependent merges while an independent sibling is still running; diamond base SHAs.
"""

from __future__ import annotations

import asyncio

from dag_driver_support import (
    _TIMEOUT_S,
    _sha,
    INITIAL_SHA,
    RunnerCall,
    FakeWorktrees,
    store,
    _make_task,
    _passing_report,
    _save_tasks,
    _make_driver,
    _await_event,
    _cancel,
)
from orchestrator.contracts import Report, Task
from orchestrator.graph.dependency_scheduler import DependencyScheduler
from orchestrator.memory.store import StateStore


def test_dependent_merges_while_independent_sibling_still_running(
    store: StateStore,
) -> None:
    async def scenario() -> None:
        b_started = asyncio.Event()
        b_release = asyncio.Event()
        c_started = asyncio.Event()
        merged_events = {tid: asyncio.Event() for tid in ("A", "B", "C")}
        fake = FakeWorktrees(merged_events=merged_events)
        calls: list[RunnerCall] = []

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
            elif task.id == "C":
                c_started.set()
            return _passing_report(task.id)

        tasks = [_make_task("A"), _make_task("B"), _make_task("C", ["A"])]
        _save_tasks(store, tasks)
        driver = _make_driver(
            DependencyScheduler(tasks), runner, store=store, worktrees=fake
        )
        run_task = asyncio.create_task(driver.run())
        try:
            await _await_event(b_started)
            await _await_event(c_started)
            await _await_event(merged_events["C"])
            assert not merged_events["B"].is_set()
            assert fake.merged_task_ids == ["A", "C"]
            c_call = next(call for call in calls if call.task_id == "C")
            assert c_call.base_sha == _sha(1)
            b_release.set()
            result = await asyncio.wait_for(run_task, timeout=_TIMEOUT_S)
        finally:
            await _cancel(run_task)
        assert set(result.merged) == {"A", "B", "C"}
        assert fake.merged_task_ids == ["A", "C", "B"]

    asyncio.run(scenario())


def test_diamond_fan_out_fan_in_pins_post_merge_base_shas(
    store: StateStore,
) -> None:
    async def scenario() -> None:
        a_started = asyncio.Event()
        b_started = asyncio.Event()
        release_ab = asyncio.Event()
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
                a_started.set()
                await release_ab.wait()
            elif task.id == "B":
                b_started.set()
                await release_ab.wait()
            return _passing_report(task.id)

        tasks = [
            _make_task("A"),
            _make_task("B"),
            _make_task("C", ["A", "B"]),
            _make_task("D", ["C"]),
        ]
        _save_tasks(store, tasks)
        driver = _make_driver(
            DependencyScheduler(tasks), runner, store=store, worktrees=fake
        )
        run_task = asyncio.create_task(driver.run())
        try:
            await _await_event(a_started)
            await _await_event(b_started)
            started = {call.task_id for call in calls}
            assert started == {"A", "B"}
            assert all(call.base_sha == INITIAL_SHA for call in calls)
            assert fake.merge_calls == []
            release_ab.set()
            result = await asyncio.wait_for(run_task, timeout=_TIMEOUT_S)
        finally:
            await _cancel(run_task)
        by_task = {call.task_id: call for call in calls}
        assert by_task["A"].base_sha == INITIAL_SHA
        assert by_task["B"].base_sha == INITIAL_SHA
        assert by_task["C"].base_sha == _sha(2)
        assert by_task["D"].base_sha == _sha(3)
        assert set(fake.merged_task_ids[:2]) == {"A", "B"}
        assert fake.merged_task_ids[2:] == ["C", "D"]
        assert set(result.merged) == {"A", "B", "C", "D"}

    asyncio.run(scenario())
