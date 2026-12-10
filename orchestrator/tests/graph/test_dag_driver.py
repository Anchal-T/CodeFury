"""Deterministic tests for DependencyScheduleDriver.

Ordering is proven with asyncio.Event gates set by fake runners, merge
doubles, and review resolvers. The only timeouts are deadlock guards
around event waits.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest

from orchestrator.contracts import Report, Task
from orchestrator.execution.executor import ExecutionOutcomeUnknownError
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.governance.retry_policy import RetryPolicy
from orchestrator.graph.dag_driver import DependencyScheduleDriver
from orchestrator.graph.dependency_scheduler import (
    DependencyScheduler,
    TaskScheduleStatus,
)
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
    )


async def _await_event(event: asyncio.Event) -> None:
    await asyncio.wait_for(event.wait(), timeout=_TIMEOUT_S)


async def _cancel(task: asyncio.Task[object]) -> None:
    if not task.done():
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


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
