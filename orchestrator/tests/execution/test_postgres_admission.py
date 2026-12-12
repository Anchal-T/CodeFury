"""ANC-15: real PostgreSQL readiness, queue pressure and reservation races."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest
from dispatch_dispatcher_support import (
    Harness,
    _request,
    pg_scope,  # noqa: F401
)
from local_executor_support import _git
from orchestrator.config import load_config
from orchestrator.contracts import Task
from orchestrator.execution.executor import AdmissionPendingError
from orchestrator.execution.integration_gate import IntegrationGate
from orchestrator.execution.postgres_assignment_store import PostgresAssignmentStore
from orchestrator.execution.postgres_dispatch_outbox import PostgresDispatchOutbox
from orchestrator.execution.scheduler import NoCapacityError
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.governance.retry_policy import RetryPolicy
from orchestrator.graph.dag_driver import DependencyScheduleDriver
from orchestrator.graph.dependency_scheduler import DependencyScheduler
from orchestrator.graph.worker_node import make_worker_runner
from test_postgres_dispatch_outbox import _node, _result

DSN = os.environ.get("TEST_POSTGRES_DSN")
pg = pytest.mark.skipif(not DSN, reason="TEST_POSTGRES_DSN is not configured")


@pytest.fixture
def harness(pg_scope, tmp_path):  # noqa: F811 - pytest injects the imported schema fixture
    instance = Harness(pg_scope, tmp_path)
    try:
        yield instance
    finally:
        instance.close()


def task(name, priority=0, dependencies=()):
    return Task(
        id=name,
        parent_id=None,
        level=0,
        status="pending",
        goal="goal",
        deliverable="code",
        priority=priority,
        dependencies=list(dependencies),
    )


def enqueue(h, t, repo="A"):
    h.state.save_task(t)
    return h.outbox.prepare_intent(replace(_request(t.id), repo_id=repo))


def active(h):
    return {
        r["repo_id"]: r["n"]
        for r in h.assignments.raw_connection().execute(
            "SELECT repo_id,count(*) AS n FROM distributed_assignments "
            "WHERE state IN ('reserved','unknown','running','queued') GROUP BY repo_id"
        )
    }


def test_config_and_dag_priority(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        "storage: {backend: postgres, postgres_dsn: 'postgresql://db/app'}\n"
        "execution:\n  executor: distributed\n"
        "  nodes: [{id: node, url: 'http://localhost:8101'}]\n"
        "concurrency: {global_slots: 5, project_slots: 2}\n"
    )
    assert load_config(config).concurrency.project_slots == 2
    waiting = [task("old"), task("new"), task("urgent", 10), task("blocked", 20, ["old"])]
    assert [t.id for t in DependencyScheduler(waiting).ready()] == ["urgent", "old", "new"]


@pytest.mark.parametrize(
    "limits",
    [
        "global_slots: 1",
        "project_slots: 1",
        "global_slots: 0, project_slots: 1",
        "global_slots: 2, project_slots: 3",
        "global_slots: 2, project_slots: true",
        "global_slots: 2, project_slots: 1",  # not a PostgreSQL distributed executor
    ],
)
def test_invalid_limits(tmp_path, limits):
    config = tmp_path / "config.yaml"
    config.write_text(f"concurrency: {{{limits}}}\n")
    with pytest.raises(ValueError):
        load_config(config)


@pg
@pytest.mark.parametrize("count", [10, 50])
def test_bounded_waves_and_no_blocked_slots(harness: Harness, count):
    h = harness
    h.assignments.enable_admission(5, 3)
    blocked = enqueue(h, task("not-ready", 100, ["missing"]))
    for i in range(count):
        enqueue(h, task(f"t-{i}", i % 3), "A" if i % 2 == 0 else "B")
    seen = []
    node = replace(_node(capacity=100), supported_runtimes=("kubernetes",))
    while len(seen) < count:
        wave = []
        for repo in ("A", "B"):
            claims = h.outbox.claim_available("batch", repo_id=repo, limit=count)
            for claim in claims:
                assignment, _ = h.outbox.reserve_and_bind(claim, [node], "kubernetes")
                h.outbox.acknowledge(claim, assignment.execution_id)
                wave.append(assignment)
                seen.append(claim.event.task_id)
        assert wave
        if len(seen) == len(wave):
            assert len(wave) == 5
        assert sum(active(h).values()) <= 5
        assert max(active(h).values()) <= 3
        for repo in ("A", "B"):
            assert not h.outbox.claim_available("second", repo_id=repo)
        for assignment in wave:
            eid = assignment.execution_id
            h.assignments.set_state(eid, "succeeded", _result(eid))
    assert set(seen) == {f"t-{i}" for i in range(count)}
    assert not active(h)
    assert h.outbox.get_event(blocked.event_id).assignment_id is None


@pg
def test_priority_fifo_and_recheck_after_claim(harness):
    h = harness
    h.assignments.enable_admission(1, 1)
    low = enqueue(h, task("low"))
    first = enqueue(h, task("first", 5))
    second = enqueue(h, task("second", 5))
    assert [t.id for t in h.state.ready_tasks()] == ["first", "second", "low"]
    # A direct submit cannot bypass the queue even with a live claim.
    claim = h.outbox.claim_specific(low.event_id, "direct")
    with pytest.raises(NoCapacityError):
        h.outbox.reserve_and_bind(claim, [_node()], "process")
    (top,) = h.outbox.claim_available("batch", repo_id="A")
    assert top.event.event_id == first.event_id
    h.state.save_task(task("first", 5, ["later"]))
    with pytest.raises(NoCapacityError):
        h.outbox.reserve_and_bind(top, [_node()], "process")
    (next_up,) = h.outbox.claim_available("batch", repo_id="A")
    assert next_up.event.event_id == second.event_id
    assert not active(h)


@pg
def test_concurrent_coordinators_share_limits_and_bound_replay(harness):
    h = harness
    h.assignments.enable_admission(3, 2)
    intents = [enqueue(h, task(f"r{i}"), "A" if i < 5 else "B") for i in range(10)]
    barrier = Barrier(10, timeout=15)

    def contend(event):
        with PostgresAssignmentStore(DSN, schema=h.schema) as peer:
            assert peer.admission_enabled
            outbox = PostgresDispatchOutbox(peer)
            claim = outbox.claim_specific(event.event_id, event.task_id)
            barrier.wait()
            try:
                return outbox.reserve_and_bind(claim, [_node()], "process")[0]
            except NoCapacityError:
                return None

    with ThreadPoolExecutor(max_workers=10) as pool:
        admitted = [a for a in pool.map(contend, intents) if a is not None]
    assert active(h) == {"A": 2, "B": 1}
    assert {a.request.task_id for a in admitted} == {"r0", "r1", "r5"}
    h.assignments.set_state(admitted[0].execution_id, "unknown")
    h.assignments.raw_connection().execute(
        "UPDATE dispatch_outbox SET claim_expires_at=now()-interval '1 second'"
    )
    (replay,) = h.outbox.claim_available("replay", repo_id="B")
    same, _ = h.outbox.reserve_and_bind(replay, [], "process")
    assert same.execution_id == admitted[-1].execution_id
    assert active(h) == {"A": 2, "B": 1}
    with pytest.raises(ValueError, match="disagree"):
        h.assignments.enable_admission(10, 4)


@pg
def test_live_submit_waits_for_capacity_then_reuses_intent(harness):
    h = harness
    h.assignments.enable_admission(1, 1)
    for name in ("one", "two"):
        h.save_task(name)
    executor = h.executor()
    first = executor.submit(_request("one"))
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(executor.submit, _request("two"))
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            event = h.outbox.event_for_request(_request("two"))
            if event is not None and event.state == "RETRY_WAIT":
                break
            time.sleep(0.01)
        assert event.state == "RETRY_WAIT" and event.assignment_id is None
        assert executor.wait(first).state == "succeeded"
        second = future.result(timeout=3)
    assert executor.wait(second).state == "succeeded"
    assert executor.submit(_request("two")) == second
    assert sum(r.physical_starts for r in h.remotes.values()) == 2
    assert not active(h)


def driver(h, executor, tasks, git_init):
    # The stub workers report a no-op commit. Back their claims with real refs
    # so this test exercises the same publication fences as a Manager run.
    repo = h.tmp_path / "integration"
    git_init(repo)
    _git(["commit", "--allow-empty", "-m", "base"], repo)
    trees = WorktreeManager(repo, h.tmp_path / "workspaces")
    base = trees.head_sha()
    for remote in h.remotes.values():
        remote.commit_sha = base
    for item in tasks:
        h.state.save_task(item)
        _git(["branch", trees.branch_name(item.id), base], repo)
    runner = make_worker_runner(
        store=h.state,
        executor=executor,
        repo_id="repo-dispatch-test",
        base_sha_provider=trees.head_sha,
        worker_timeout_s=30,
        test_command=["python", "-c", "pass"],
        max_workers=3,
    )
    return DependencyScheduleDriver(
        DependencyScheduler(tasks, already_failed=["broken"]),
        runner,
        store=h.state,
        worktrees=trees,
        integration=IntegrationGate(repo, [sys.executable, "-c", "pass"]),
        retry_policy=RetryPolicy(),
        base_sha_provider=trees.head_sha,
    )


@pg
def test_real_dag_conserves_slots_and_excludes_failed_prerequisites(harness, git_init):
    h = harness
    h.assignments.enable_admission(3, 2)
    tasks = [task(f"d{i}") for i in range(10)]
    tasks.extend([task("dependent", 2, ["d0"]), task("blocked", 9, ["broken"])])
    run = asyncio.run(driver(h, h.executor(), tasks, git_init).run())
    assert set(run.merged) == {f"d{i}" for i in range(10)} | {"dependent"}
    assert run.blocked == ["blocked"]
    assert "blocked" not in run.dispatched
    assert sum(r.physical_starts for r in h.remotes.values()) == 11
    assert not active(h)


@pg
def test_expired_attempt_cannot_reserve(harness):
    h = harness
    h.assignments.enable_admission(1, 1)
    event = enqueue(h, task("old"))
    assert h.state.claim_attempt("old", 1, "leader")
    claim = h.outbox.claim_specific(event.event_id, "leader")
    h.assignments.raw_connection().execute(
        "UPDATE task_attempts SET lease_expires_at=now()-interval '1 second'"
    )
    with pytest.raises(NoCapacityError):
        h.outbox.reserve_and_bind(claim, [_node()], "process")
    assert not active(h)


@pg
def test_pressure_deadline_does_not_mark_failed_or_consume_a_new_attempt(harness, git_init):
    h = harness
    h.assignments.enable_admission(1, 1)
    executor = h.executor()
    executor._dispatch_recovery_deadline_s = 0.02
    h.registry.statuses = [replace(s, capacity_slots=0) for s in h.registry.statuses]
    with pytest.raises(AdmissionPendingError):
        asyncio.run(driver(h, executor, [task("wait")], git_init).run())
    assert h.state.get_task("wait").status == "in_progress"
    assert h.outbox.completion_outcome("wait", 1) is None
    assert h.outbox.event_for_request(_request("wait")).state == "RETRY_WAIT"
    assert not active(h)


@pg
def test_wait_for_another_coordinators_unbound_claim_preserves_intent(harness):
    h = harness
    h.assignments.enable_admission(1, 1)
    request = _request("claimed")
    h.save_task(request.task_id)
    event = h.outbox.prepare_intent(request)
    assert h.outbox.claim_specific(event.event_id, "other") is not None
    executor = h.executor()
    executor._dispatch_recovery_deadline_s = 0.02
    with pytest.raises(AdmissionPendingError):
        executor.submit(request)
    pending = h.outbox.get_event(event.event_id)
    assert pending.state == "CLAIMED" and pending.assignment_id is None
    assert h.outbox.completion_outcome(request.task_id, 1) is None
    assert not active(h)
