"""Dispatcher fault-injection tests against real PostgreSQL (ANC-10).

The counting remote plays the Worker Service role: it dedupes by
(repo, task, attempt) + immutable payload hash exactly like the real
Worker Service execution store, and counts physical execution starts so a
replayed delivery can be proven not to launch duplicate work.
"""

from __future__ import annotations

import os
import threading
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest

from orchestrator.config_models import WorkerNodeConfig
from orchestrator.contracts import Task
from orchestrator.execution.distributed_executor import DistributedExecutor
from orchestrator.execution.execution_store_models import canonical_request
from orchestrator.execution.executor import (
    ExecutionConflictError,
    ExecutionHandle,
    ExecutionOutcomeUnknownError,
    ExecutionRequest,
    ExecutionRequestError,
    ExecutionResult,
)
from orchestrator.execution.node_registry import WorkerNodeStatus
from orchestrator.execution.postgres_assignment_store import PostgresAssignmentStore
from orchestrator.execution.postgres_dispatch_outbox import PostgresDispatchOutbox
from orchestrator.execution.scheduler import NoCapacityError
from orchestrator.memory.postgres_store import PostgresStateStore

DSN = os.environ.get("TEST_POSTGRES_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="TEST_POSTGRES_DSN is not configured")

_NODES = (
    WorkerNodeConfig("worker-a", "http://127.0.0.1:8101"),
    WorkerNodeConfig("worker-b", "http://127.0.0.1:8102"),
)


def _status(node: WorkerNodeConfig, *, capacity: int = 4, service_id: str | None = None, online: bool = True) -> WorkerNodeStatus:
    return WorkerNodeStatus(
        node_id=node.node_id,
        base_url=node.base_url,
        online=online,
        service_id=(service_id or f"service-{node.node_id}") if online else None,
        supported_runtimes=("process",) if online else (),
        capacity_slots=capacity if online else 0,
        active_executions=0,
    )


class StubRegistry:
    def __init__(self, statuses):
        self.statuses = list(statuses)

    def probe(self):
        return list(self.statuses)

    def probe_node(self, node_id: str):
        status = next((s for s in self.statuses if s.node_id == node_id), None)
        if status is not None:
            return status
        node = next(n for n in _NODES if n.node_id == node_id)
        return _status(node, online=False)

    def close(self):
        pass


class CountingRemote:
    """Worker-Service double: idempotent submit, physical-start counter."""

    def __init__(self, node_id: str) -> None:
        self.node_id = node_id
        self.service_id = f"service-{node_id}"
        self.lock = threading.Lock()
        self.physical_starts = 0
        self.submit_calls = 0
        self.submitted: list[ExecutionRequest] = []
        self._by_identity: dict[tuple[str, str, int], tuple[str, str]] = {}
        self.results: dict[str, ExecutionResult] = {}
        self.review_calls: list[tuple] = []
        self.mode = "ok"  # ok | lose_response | lose_first | reject_request | reject_conflict

    def submit(self, request: ExecutionRequest, *, expected_service_id: str | None = None):
        _, request_hash = canonical_request(request)
        identity = (request.repo_id, request.task_id, request.attempt)
        with self.lock:
            self.submit_calls += 1
            self.submitted.append(request)
            existing = self._by_identity.get(identity)
            if existing is not None and existing[0] != request_hash:
                raise ExecutionConflictError("different inputs for same identity")
            if self.mode == "reject_request":
                raise ExecutionRequestError("request definitively invalid")
            if self.mode == "reject_conflict":
                raise ExecutionConflictError("workspace collision")
            if existing is None:
                remote_id = f"{self.node_id}-remote-{request.task_id}-{request.attempt}"
                self._by_identity[identity] = (request_hash, remote_id)
                self.physical_starts += 1
            else:
                remote_id = existing[1]
        if self.mode == "lose_response":
            raise RuntimeError("connection lost after acceptance")
        if self.mode == "lose_first":
            self.mode = "ok"
            raise RuntimeError("connection lost after acceptance")
        return ExecutionHandle(remote_id)

    def remote_id_for(self, task_id: str, attempt: int = 1) -> str:
        return self._by_identity[("repo-dispatch-test", task_id, attempt)][1]

    def status(self, handle):
        result = self.results.get(handle.execution_id)
        return result.state if result else "running"

    def wait(self, handle):
        result = self.results.get(handle.execution_id)
        if result is None:
            result = ExecutionResult(
                execution_id=handle.execution_id, state="succeeded",
                worker_exit_code=0, test_exit_code=0, worker_timed_out=False,
                test_timed_out=False, worker_duration_s=0.1, tests_passed=True,
                blocked_marker=False, stdout="ok", stderr="", test_output="",
                diff_ref="branch", commit_sha="e" * 40,
            )
            self.results[handle.execution_id] = result
        return result

    def cancel(self, handle):
        return True

    def resolve_review(self, task_id, attempt, retry=False, *, expected_service_id):
        self.review_calls.append((task_id, attempt, retry, expected_service_id))
        return None

    def reattach(self, handle, request, *, retry_authorized=False, previous_sha=None):
        return None

    def shutdown(self):
        pass


@pytest.fixture
def pg_scope():
    psycopg = pytest.importorskip("psycopg")
    from psycopg import sql

    schema = f"anc10d_{uuid4().hex}"
    with psycopg.connect(DSN, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    yield schema
    with psycopg.connect(DSN, autocommit=True) as connection:
        connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def _schema_dsn(schema: str) -> str:
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    base = conninfo_to_dict(DSN)
    base.pop("options", None)
    return make_conninfo(**base, options=f"-c search_path={schema}")


def _request(task_id: str, attempt: int = 1, *, prompt: str = "implement", base_sha: str = "a" * 40) -> ExecutionRequest:
    return ExecutionRequest(
        repo_id="repo-dispatch-test",
        task_id=task_id,
        attempt=attempt,
        base_sha=base_sha,
        prompt=prompt,
        test_command=("python", "-c", "pass"),
        worker_timeout_s=30,
        test_timeout_s=10,
        commit_message=f"worker({task_id}): implement",
    )


class Harness:
    def __init__(self, schema: str, tmp_path: Path):
        self.schema = schema
        self.assignments = PostgresAssignmentStore(DSN, schema=schema)
        self.state = PostgresStateStore(_schema_dsn(schema))
        self.state.init_schema()
        self.outbox = PostgresDispatchOutbox(self.assignments)
        self.registry = StubRegistry([_status(n) for n in _NODES])
        self.remotes = {n.node_id: CountingRemote(n.node_id) for n in _NODES}
        self.tmp_path = tmp_path

    def save_task(self, task_id: str) -> None:
        self.state.save_task(
            Task(id=task_id, parent_id=None, level=0, goal="g", deliverable="d", status="pending")
        )

    def executor(self, dispatcher_id: str = "coordinator-1") -> DistributedExecutor:
        return DistributedExecutor(
            nodes=_NODES,
            worktrees=object(),  # type: ignore[arg-type]
            repo_id="repo-dispatch-test",
            runtime="process",
            assignment_db=self.tmp_path / "assignments.db",
            registry=self.registry,  # type: ignore[arg-type]
            assignment_store=self.assignments,
            owns_assignment_store=False,
            remote_executors=self.remotes,  # type: ignore[arg-type]
            dispatch_outbox=self.outbox,
            dispatcher_id=dispatcher_id,
            dispatch_recovery_deadline_s=2.0,
        )

    def close(self) -> None:
        self.assignments.close()
        self.state.close()


@pytest.fixture
def harness(pg_scope, tmp_path):
    h = Harness(pg_scope, tmp_path)
    try:
        yield h
    finally:
        h.close()


def _make_due(harness: Harness, task_id: str) -> None:
    """Simulate the UNKNOWN backoff elapsing before a restart reconcile."""
    connection = harness.assignments.raw_connection()
    with harness.assignments.lock:
        connection.execute(
            "UPDATE dispatch_outbox SET available_at=clock_timestamp() "
            "WHERE task_id=%s",
            (task_id,),
        )


def test_submit_delivers_through_outbox_once(harness: Harness) -> None:
    task_id = f"submit-{uuid4().hex}"
    harness.save_task(task_id)
    executor = harness.executor()
    handle = executor.submit(_request(task_id))
    event = harness.outbox.event_for_request(_request(task_id))
    assert event is not None and event.state == "ACKNOWLEDGED"
    assert event.remote_execution_id is not None
    assignment = harness.assignments.get_by_id(handle.execution_id)
    assert assignment is not None
    assert assignment.remote_execution_id == event.remote_execution_id
    total_starts = sum(r.physical_starts for r in harness.remotes.values())
    assert total_starts == 1
    # Replay of the same submit is recovered, not re-executed.
    again = executor.submit(_request(task_id))
    assert again == handle
    assert sum(r.physical_starts for r in harness.remotes.values()) == 1


def test_lost_response_recovers_same_execution_after_restart(harness: Harness) -> None:
    task_id = f"lost-{uuid4().hex}"
    harness.save_task(task_id)
    harness.state.record_dispatch_attempt(task_id, 1, "a" * 40)
    remote_a = harness.remotes["worker-a"]
    remote_a.mode = "lose_response"
    executor = harness.executor()
    with pytest.raises(ExecutionOutcomeUnknownError):
        executor.submit(_request(task_id))
    assert remote_a.physical_starts == 1
    event = harness.outbox.event_for_request(_request(task_id))
    assert event is not None and event.state == "UNKNOWN"
    assert event.assignment_id is not None
    pinned_node = event.node_id
    assert pinned_node == "worker-a"
    remote_id = remote_a.remote_id_for(task_id)

    remote_a.mode = "ok"
    _make_due(harness, task_id)
    restarted = harness.executor(dispatcher_id="coordinator-2")
    outcomes = restarted.reconcile_dispatch_outbox()
    assert [o.state for o in outcomes] == ["ACKNOWLEDGED"]
    assert remote_a.physical_starts == 1
    event = harness.outbox.event_for_request(_request(task_id))
    assert event is not None and event.state == "ACKNOWLEDGED"
    assert event.remote_execution_id == remote_id
    # A later duplicate submit returns the same handle without new work.
    handle = restarted.submit(_request(task_id))
    result = restarted.wait(handle)
    assert result.state == "succeeded"
    assert remote_a.physical_starts == 1


def test_crash_before_http_then_reconcile_starts_exactly_once(harness: Harness) -> None:
    task_id = f"prehttp-{uuid4().hex}"
    harness.save_task(task_id)
    event = harness.outbox.prepare_intent(_request(task_id))
    assert event.state == "PENDING"
    assert sum(r.physical_starts for r in harness.remotes.values()) == 0
    executor = harness.executor(dispatcher_id="restarted")
    outcomes = executor.reconcile_dispatch_outbox()
    assert [o.state for o in outcomes] == ["ACKNOWLEDGED"]
    assert sum(r.physical_starts for r in harness.remotes.values()) == 1


def test_capacity_exhausted_retains_intent_without_assignment(harness: Harness) -> None:
    task_id = f"cap-{uuid4().hex}"
    harness.save_task(task_id)
    harness.registry.statuses = [_status(n, capacity=0) for n in _NODES]
    executor = harness.executor()
    with pytest.raises(NoCapacityError):
        executor.submit(_request(task_id))
    event = harness.outbox.event_for_request(_request(task_id))
    assert event is not None and event.state == "RETRY_WAIT"
    assert event.assignment_id is None
    assert harness.assignments.get_for_request("repo-dispatch-test", task_id, 1) is None
    assert sum(r.physical_starts for r in harness.remotes.values()) == 0

    harness.registry.statuses = [_status(n) for n in _NODES]
    handle = executor.submit(_request(task_id))
    assert handle.execution_id
    assert sum(r.physical_starts for r in harness.remotes.values()) == 1


def test_service_identity_change_keeps_unknown_pinned(harness: Harness) -> None:
    task_id = f"identity-{uuid4().hex}"
    harness.save_task(task_id)
    remote_a = harness.remotes["worker-a"]
    remote_a.mode = "lose_response"
    executor = harness.executor()
    with pytest.raises(ExecutionOutcomeUnknownError):
        executor.submit(_request(task_id))
    assert remote_a.physical_starts == 1

    remote_a.mode = "ok"
    harness.registry.statuses = [
        _status(_NODES[0], service_id="impostor-service"),
        _status(_NODES[1]),
    ]
    _make_due(harness, task_id)
    outcomes = executor.reconcile_dispatch_outbox()
    assert [o.state for o in outcomes] == ["UNKNOWN"]
    assert harness.remotes["worker-b"].physical_starts == 0
    assert remote_a.physical_starts == 1
    event = harness.outbox.event_for_request(_request(task_id))
    assert event is not None and event.state == "UNKNOWN"
    assert "identity" in (event.last_error or "")


def test_definitive_rejection_releases_reservation_and_never_retries(harness: Harness) -> None:
    task_id = f"reject-{uuid4().hex}"
    harness.save_task(task_id)
    for node, remote in harness.remotes.items():
        remote.mode = "reject_request"
    executor = harness.executor()
    with pytest.raises(ExecutionRequestError):
        executor.submit(_request(task_id))
    event = harness.outbox.event_for_request(_request(task_id))
    assert event is not None and event.state == "REJECTED"
    assert event.error_kind == "request"
    assert harness.assignments.get_for_request("repo-dispatch-test", task_id, 1) is None
    calls_before = sum(r.submit_calls for r in harness.remotes.values())
    assert executor.reconcile_dispatch_outbox() == []
    assert sum(r.submit_calls for r in harness.remotes.values()) == calls_before


def test_late_conflict_after_ambiguous_delivery_stays_unknown_pinned(harness: Harness) -> None:
    task_id = f"lateconflict-{uuid4().hex}"
    harness.save_task(task_id)
    remote_a = harness.remotes["worker-a"]
    remote_a.mode = "lose_response"
    executor = harness.executor()
    with pytest.raises(ExecutionOutcomeUnknownError):
        executor.submit(_request(task_id))
    remote_a.mode = "reject_conflict"
    _make_due(harness, task_id)
    outcomes = executor.reconcile_dispatch_outbox()
    assert [o.state for o in outcomes] == ["UNKNOWN"]
    event = harness.outbox.event_for_request(_request(task_id))
    assert event is not None and event.state == "UNKNOWN"
    assert event.assignment_id is not None
    assert harness.assignments.get_for_request("repo-dispatch-test", task_id, 1) is not None
    assert harness.remotes["worker-b"].physical_starts == 0


def test_changed_payload_for_same_identity_is_rejected_without_execution(harness: Harness) -> None:
    task_id = f"changed-{uuid4().hex}"
    harness.save_task(task_id)
    executor = harness.executor()
    executor.submit(_request(task_id))
    with pytest.raises(ExecutionConflictError):
        executor.submit(replace(_request(task_id), test_command=("python", "-c", "evil")))
    assert sum(r.physical_starts for r in harness.remotes.values()) == 1


def test_replay_with_rebuilt_prompt_recovers_stored_request(harness: Harness) -> None:
    task_id = f"replay-{uuid4().hex}"
    harness.save_task(task_id)
    executor = harness.executor()
    original = _request(task_id, prompt="original prompt with retry feedback")
    handle = executor.submit(original)
    # A restarted worker rebuilds the prompt without the old feedback; the
    # stored immutable request must win instead of conflicting or diverging.
    rebuilt = _request(task_id, prompt="rebuilt prompt without feedback")
    again = executor.submit(rebuilt)
    assert again == handle
    assert sum(r.physical_starts for r in harness.remotes.values()) == 1
    submitted_prompts = [r.submitted[0].prompt for r in harness.remotes.values() if r.submitted]
    assert submitted_prompts == ["original prompt with retry feedback"]


def test_lost_first_response_recovers_inside_submit(harness: Harness) -> None:
    task_id = f"losefirst-{uuid4().hex}"
    harness.save_task(task_id)
    harness.remotes["worker-a"].mode = "lose_first"
    harness.remotes["worker-b"].mode = "lose_first"
    executor = harness.executor()
    handle = executor.submit(_request(task_id))
    assert handle.execution_id
    assert sum(r.physical_starts for r in harness.remotes.values()) == 1
    event = harness.outbox.event_for_request(_request(task_id))
    assert event is not None and event.state == "ACKNOWLEDGED"


def test_rejected_event_reports_rejected_not_claimed(harness: Harness) -> None:
    task_id = f"rejectstate-{uuid4().hex}"
    harness.save_task(task_id)
    for remote in harness.remotes.values():
        remote.mode = "reject_request"
    executor = harness.executor()
    with pytest.raises(ExecutionRequestError):
        executor.submit(_request(task_id))
    event = harness.outbox.event_for_request(_request(task_id))
    assert event is not None
    calls_before = sum(r.submit_calls for r in harness.remotes.values())
    outcome = executor._dispatcher.deliver_event(event.event_id)
    assert outcome.state == "REJECTED"
    assert isinstance(outcome.error, ExecutionRequestError)
    assert sum(r.submit_calls for r in harness.remotes.values()) == calls_before


def test_reconcile_delivers_prior_review_before_retry_binding(harness: Harness) -> None:
    task_id = f"reviewbind-{uuid4().hex}"
    harness.save_task(task_id)
    first = harness.assignments.reserve_or_get(
        _request(task_id), harness.registry.probe(), "process"
    )
    harness.assignments.bind_remote_execution_id(first.execution_id, "remote-attempt-1")
    harness.assignments.set_state(
        first.execution_id,
        "succeeded",
        ExecutionResult(
            execution_id="remote-attempt-1", state="succeeded", worker_exit_code=0,
            test_exit_code=0, worker_timed_out=False, test_timed_out=False,
            worker_duration_s=0.1, tests_passed=True, blocked_marker=False,
            stdout="", stderr="", test_output="", diff_ref="branch",
            commit_sha="e" * 40,
        ),
    )
    harness.assignments.resolve_review("repo-dispatch-test", task_id, 1, retry=True)
    harness.state.record_dispatch_attempt(task_id, 2, "d" * 40)
    request2 = _request(task_id, attempt=2, base_sha="d" * 40)
    harness.outbox.prepare_intent(request2)

    executor = harness.executor(dispatcher_id="reconciler")
    outcomes = executor.reconcile_dispatch_outbox()
    assert [o.state for o in outcomes] == ["ACKNOWLEDGED"]
    pinned = harness.remotes[first.node_id]
    assert pinned.review_calls == [(task_id, 1, True, first.service_id)]
    submitted = [r for r in pinned.submitted if r.attempt == 2]
    assert submitted and submitted[0].base_sha == "e" * 40


def test_expired_claim_recovery_by_second_coordinator(harness: Harness) -> None:
    task_id = f"expire-{uuid4().hex}"
    harness.save_task(task_id)
    event = harness.outbox.prepare_intent(_request(task_id))
    claim = harness.outbox.claim_specific(event.event_id, "dead-dispatcher", lease_s=60)
    assert claim is not None
    connection = harness.assignments.raw_connection()
    with harness.assignments.lock:
        connection.execute(
            "UPDATE dispatch_outbox SET claim_expires_at=clock_timestamp() "
            "- INTERVAL '1 second' WHERE event_id=%s",
            (event.event_id,),
        )
    executor = harness.executor(dispatcher_id="recovery-coordinator")
    outcomes = executor.reconcile_dispatch_outbox()
    assert [o.state for o in outcomes] == ["ACKNOWLEDGED"]
    recovered = harness.outbox.get_event(event.event_id)
    assert recovered is not None
    assert recovered.event_id == event.event_id
    assert recovered.claim_generation == claim.generation + 1
    assert sum(r.physical_starts for r in harness.remotes.values()) == 1


def test_terminal_execution_recovered_without_reexecution(harness: Harness) -> None:
    task_id = f"terminal-{uuid4().hex}"
    harness.save_task(task_id)
    executor = harness.executor()
    handle = executor.submit(_request(task_id))
    result = executor.wait(handle)
    assert result.state == "succeeded"
    calls = sum(r.submit_calls for r in harness.remotes.values())

    restarted = harness.executor(dispatcher_id="coordinator-2")
    handle2 = restarted.submit(_request(task_id))
    assert handle2 == handle
    again = restarted.wait(handle2)
    assert again.state == "succeeded"
    assert sum(r.submit_calls for r in harness.remotes.values()) == calls
    assert sum(r.physical_starts for r in harness.remotes.values()) == 1


def test_replayed_dispatch_does_not_consume_another_logical_attempt(harness: Harness) -> None:
    task_id = f"attempts-{uuid4().hex}"
    harness.save_task(task_id)
    executor = harness.executor()
    request = _request(task_id, attempt=1)
    first = executor.submit(request)
    second = executor.submit(request)
    executor.reconcile_dispatch_outbox()
    assert second == first
    assert harness.assignments.get_for_request("repo-dispatch-test", task_id, 2) is None
    assert sum(r.physical_starts for r in harness.remotes.values()) == 1
    assert sum(r.submit_calls for r in harness.remotes.values()) == 1
