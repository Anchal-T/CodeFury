"""Real-PostgreSQL transactional dispatch outbox tests (ANC-10)."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from uuid import uuid4

import pytest

from orchestrator.contracts import Task
from orchestrator.execution.dispatch_outbox import StaleDispatchClaimError
from orchestrator.execution.executor import (
    ExecutionConflictError,
    ExecutionRequest,
    ExecutionResult,
)
from orchestrator.execution.node_registry import WorkerNodeStatus
from orchestrator.execution.postgres_assignment_store import PostgresAssignmentStore
from orchestrator.execution.postgres_dispatch_outbox import PostgresDispatchOutbox
from orchestrator.execution.scheduler import NoCapacityError

DSN = os.environ.get("TEST_POSTGRES_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="TEST_POSTGRES_DSN is not configured")


def _pg():
    return pytest.importorskip("psycopg")


def _schema_dsn(schema: str) -> str:
    _pg()
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    base = conninfo_to_dict(DSN)
    base.pop("options", None)
    return make_conninfo(**base, options=f"-c search_path={schema}")


@pytest.fixture
def pg_scope():
    psycopg = _pg()
    from psycopg import sql

    schema = f"anc10_{uuid4().hex}"
    with psycopg.connect(DSN, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    yield schema
    with psycopg.connect(DSN, autocommit=True) as connection:
        connection.execute(
            sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema))
        )


def _stores(schema: str):
    from orchestrator.execution.postgres_assignment_store import PostgresAssignmentStore
    from orchestrator.execution.postgres_dispatch_outbox import PostgresDispatchOutbox
    from orchestrator.memory.postgres_store import PostgresStateStore

    assignments = PostgresAssignmentStore(DSN, schema=schema)
    state = PostgresStateStore(_schema_dsn(schema))
    state.init_schema()
    outbox = PostgresDispatchOutbox(assignments)
    return assignments, state, outbox


def _request(task_id: str, attempt: int = 1, *, base_sha: str = "a" * 40, prompt: str = "implement") -> ExecutionRequest:
    return ExecutionRequest(
        repo_id="repo-outbox-test",
        task_id=task_id,
        attempt=attempt,
        base_sha=base_sha,
        prompt=prompt,
        test_command=("python", "-c", "pass"),
        worker_timeout_s=30,
        test_timeout_s=10,
        commit_message=f"worker({task_id}): implement",
    )


def _node(name: str = "worker-a", capacity: int = 10) -> WorkerNodeStatus:
    return WorkerNodeStatus(
        node_id=name,
        base_url="http://127.0.0.1:8101",
        online=True,
        service_id=f"service-{name}",
        supported_runtimes=("process",),
        capacity_slots=capacity,
        active_executions=0,
    )


def _save_task(state, task_id: str) -> None:
    state.save_task(
        Task(id=task_id, parent_id=None, level=0, goal="g", deliverable="d", status="pending")
    )


def _result(execution_id: str, commit_sha: str = "b" * 40) -> ExecutionResult:
    return ExecutionResult(
        execution_id=execution_id,
        state="succeeded",
        worker_exit_code=0,
        test_exit_code=0,
        worker_timed_out=False,
        test_timed_out=False,
        worker_duration_s=0.2,
        tests_passed=True,
        blocked_marker=False,
        stdout="",
        stderr="",
        test_output="",
        diff_ref="branch",
        commit_sha=commit_sha,
    )


def _expire_claim(assignments, event_id: str) -> None:
    connection = assignments.raw_connection()
    with assignments.lock:
        connection.execute(
            "UPDATE dispatch_outbox SET claim_expires_at=clock_timestamp() "
            "- INTERVAL '1 second' WHERE event_id=%s",
            (event_id,),
        )


def test_prepare_intent_is_atomic_idempotent_and_immutable(pg_scope) -> None:
    assignments, state, outbox = _stores(pg_scope)
    try:
        task_id = f"prepare-{uuid4().hex}"
        _save_task(state, task_id)
        request = _request(task_id)
        event = outbox.prepare_intent(request)
        assert event.state == "PENDING"
        assert event.payload_hash
        events = state.schedule_events_for_tasks([task_id])
        assert events == [
            {
                "task_id": task_id,
                "attempt": 1,
                "event_type": "dispatch",
                "outcome": None,
                "base_sha": "a" * 40,
            }
        ]
        again = outbox.prepare_intent(request)
        assert again.event_id == event.event_id
        with pytest.raises(ExecutionConflictError, match="different inputs"):
            outbox.prepare_intent(replace(request, prompt="changed"))
        with pytest.raises(ExecutionConflictError, match="base revision"):
            outbox.prepare_intent(_request(task_id, base_sha="c" * 40))
    finally:
        assignments.close()
        state.close()


def test_prepare_intent_rolls_back_schedule_event_on_outbox_failure(pg_scope) -> None:
    psycopg = _pg()
    assignments, state, outbox = _stores(pg_scope)
    try:
        task_id = f"rollback-{uuid4().hex}"
        _save_task(state, task_id)
        connection = assignments.raw_connection()
        with assignments.lock, connection.transaction():
            connection.execute(f'SET LOCAL search_path TO "{pg_scope}"')
            connection.execute(
                """CREATE FUNCTION reject_outbox_insert() RETURNS trigger AS $$
                BEGIN RAISE EXCEPTION 'forced outbox failure'; END;
                $$ LANGUAGE plpgsql"""
            )
            connection.execute(
                """CREATE TRIGGER reject_outbox_insert
                BEFORE INSERT ON dispatch_outbox
                FOR EACH ROW EXECUTE FUNCTION reject_outbox_insert()"""
            )
        with pytest.raises(psycopg.Error, match="forced outbox failure"):
            outbox.prepare_intent(_request(task_id))
        assert state.schedule_events_for_tasks([task_id]) == []
        assert outbox.event_for_request(_request(task_id)) is None
    finally:
        assignments.close()
        state.close()


def test_concurrent_prepare_creates_one_logical_event(pg_scope) -> None:
    assignments, state, outbox = _stores(pg_scope)
    try:
        task_id = f"concurrent-{uuid4().hex}"
        _save_task(state, task_id)
        request = _request(task_id)

        def prepare(_index: int) -> str:
            with PostgresAssignmentStore(DSN, schema=pg_scope) as store:
                return PostgresDispatchOutbox(store).prepare_intent(request).event_id

        with ThreadPoolExecutor(max_workers=8) as pool:
            event_ids = list(pool.map(prepare, range(8)))
        assert len(set(event_ids)) == 1
    finally:
        assignments.close()
        state.close()


def test_claim_fencing_expired_recovery_and_stale_acknowledgement(pg_scope) -> None:
    assignments, state, outbox = _stores(pg_scope)
    try:
        task_id = f"claim-{uuid4().hex}"
        _save_task(state, task_id)
        request = _request(task_id)
        event = outbox.prepare_intent(request)

        claim_a = outbox.claim_specific(event.event_id, "dispatcher-a", lease_s=60)
        assert claim_a is not None and claim_a.generation == 1
        assert outbox.claim_specific(event.event_id, "dispatcher-b", lease_s=60) is None
        assert outbox.claim_available("dispatcher-b", limit=10, lease_s=60) == []

        _expire_claim(assignments, event.event_id)
        claim_b = outbox.claim_specific(event.event_id, "dispatcher-b", lease_s=60)
        assert claim_b is not None
        assert claim_b.event.event_id == event.event_id
        assert claim_b.generation == claim_a.generation + 1

        assignment, _effective = outbox.reserve_and_bind(claim_b, [_node()], "process")
        with pytest.raises(StaleDispatchClaimError):
            outbox.acknowledge(claim_a, "remote-1")
        with pytest.raises(StaleDispatchClaimError):
            outbox.mark_unknown(claim_a, "stale", backoff_s=1)

        acked = outbox.acknowledge(claim_b, "remote-1")
        assert acked.state == "ACKNOWLEDGED"
        assert acked.acknowledged_at is not None
        stored = assignments.get_by_id(assignment.execution_id)
        assert stored is not None
        assert stored.remote_execution_id == "remote-1"
        assert stored.state == "queued"
    finally:
        assignments.close()
        state.close()


def test_claim_renewal_extends_only_current_generation(pg_scope) -> None:
    assignments, state, outbox = _stores(pg_scope)
    try:
        task_id = f"renew-{uuid4().hex}"
        _save_task(state, task_id)
        event = outbox.prepare_intent(_request(task_id))
        claim_a = outbox.claim_specific(event.event_id, "dispatcher-a", lease_s=60)
        assert claim_a is not None
        first_expiry = claim_a.event.claim_expires_at
        assert outbox.renew_claim(claim_a, 120) is True
        renewed = outbox.get_event(event.event_id)
        assert renewed is not None and first_expiry is not None
        assert renewed.claim_expires_at is not None
        assert renewed.claim_expires_at > first_expiry

        _expire_claim(assignments, event.event_id)
        claim_b = outbox.claim_specific(event.event_id, "dispatcher-b", lease_s=60)
        assert claim_b is not None
        assert outbox.renew_claim(claim_a, 60) is False
        assert outbox.renew_claim(claim_b, 60) is True
    finally:
        assignments.close()
        state.close()


def test_reserve_and_bind_freezes_effective_retry_request(pg_scope) -> None:
    assignments, state, outbox = _stores(pg_scope)
    try:
        task_id = f"retry-{uuid4().hex}"
        _save_task(state, task_id)
        first = assignments.reserve_or_get(_request(task_id), [_node()], "process")
        assignments.bind_remote_execution_id(first.execution_id, "remote-attempt-1")
        assignments.set_state(first.execution_id, "succeeded", _result("remote-attempt-1"))
        assignments.resolve_review("repo-outbox-test", task_id, 1, retry=True)

        request2 = _request(task_id, attempt=2, base_sha="d" * 40)
        state.record_dispatch_attempt(task_id, 2, "d" * 40)
        event = outbox.prepare_intent(request2)
        claim = outbox.claim_specific(event.event_id, "dispatcher-a", lease_s=60)
        assert claim is not None
        assignment, effective = outbox.reserve_and_bind(claim, [_node()], "process")
        assert assignment.request.base_sha == "d" * 40
        assert assignment.request.attempt == 2
        assert effective.base_sha == "b" * 40
        stored_event = outbox.get_event(event.event_id)
        assert stored_event is not None
        assert stored_event.effective_payload is not None
        assert stored_event.effective_payload_hash != stored_event.payload_hash
        assert stored_event.assignment_id == assignment.execution_id
        assert stored_event.node_id == assignment.node_id
        assert stored_event.service_id == assignment.service_id
    finally:
        assignments.close()
        state.close()


def test_capacity_failure_retains_unbound_intent(pg_scope) -> None:
    assignments, state, outbox = _stores(pg_scope)
    try:
        task_id = f"capacity-{uuid4().hex}"
        _save_task(state, task_id)
        event = outbox.prepare_intent(_request(task_id))
        claim = outbox.claim_specific(event.event_id, "dispatcher-a", lease_s=60)
        assert claim is not None
        with pytest.raises(NoCapacityError):
            outbox.reserve_and_bind(
                claim, [_node(capacity=0)], "process"
            )
        retained = outbox.get_event(event.event_id)
        assert retained is not None
        assert retained.assignment_id is None
        assert assignments.get_for_request("repo-outbox-test", task_id, 1) is None
        outbox.mark_retry_wait(claim, "no capacity", backoff_s=5)
        retained = outbox.get_event(event.event_id)
        assert retained is not None and retained.state == "RETRY_WAIT"
        assert retained.delivery_attempts == 1
    finally:
        assignments.close()
        state.close()


def test_immutable_payload_cannot_be_rewritten(pg_scope) -> None:
    psycopg = _pg()
    assignments, state, outbox = _stores(pg_scope)
    try:
        task_id = f"immutable-{uuid4().hex}"
        _save_task(state, task_id)
        event = outbox.prepare_intent(_request(task_id))
        connection = assignments.raw_connection()
        with assignments.lock:
            with pytest.raises(psycopg.Error, match="immutable"):
                connection.execute(
                    "UPDATE dispatch_outbox SET immutable_payload='{}' "
                    "WHERE event_id=%s",
                    (event.event_id,),
                )
    finally:
        assignments.close()
        state.close()
