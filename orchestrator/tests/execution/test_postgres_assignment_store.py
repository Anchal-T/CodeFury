"""Opt-in integration checks for the shared PostgreSQL assignment store."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from uuid import uuid4

import pytest

from orchestrator.execution.assignment_store import NoCapacityError
from orchestrator.execution.executor import (
    ExecutionConflictError,
    ExecutionRequest,
    ExecutionResult,
    TerminalState,
)
from orchestrator.execution.node_registry import WorkerNodeStatus


def _request(task_id: str = "task-1", attempt: int = 1) -> ExecutionRequest:
    return ExecutionRequest(
        repo_id="repo-postgres-test",
        task_id=task_id,
        attempt=attempt,
        base_sha="a" * 40,
        prompt="implement the task",
        test_command=("python", "-c", "pass"),
        worker_timeout_s=30,
        test_timeout_s=10,
        commit_message=f"worker({task_id}): implement the task",
    )


def _node(name: str, capacity: int = 10) -> WorkerNodeStatus:
    return WorkerNodeStatus(
        node_id=name,
        base_url=f"http://127.0.0.1:{8000 + ord(name[-1])}",
        online=True,
        service_id=f"service-{name}",
        supported_runtimes=("process",),
        capacity_slots=capacity,
        active_executions=0,
    )


def _result(
    execution_id: str = "remote-1", state: TerminalState = "succeeded"
) -> ExecutionResult:
    return ExecutionResult(
        execution_id=execution_id,
        state=state,
        worker_exit_code=0 if state == "succeeded" else 1,
        test_exit_code=0,
        worker_timed_out=False,
        test_timed_out=False,
        worker_duration_s=0.2,
        tests_passed=state == "succeeded",
        blocked_marker=False,
        stdout="",
        stderr="",
        test_output="",
        diff_ref="branch",
        commit_sha="b" * 40,
    )


@pytest.fixture
def postgres_scope():
    dsn = os.environ.get("TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("set TEST_POSTGRES_DSN to run PostgreSQL integration tests")
    psycopg = pytest.importorskip("psycopg")
    from psycopg import sql

    schema = f"anc8_{uuid4().hex}"
    with psycopg.connect(dsn, autocommit=True) as connection:
        connection.execute(
            sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema))
        )
    try:
        yield dsn, schema
    finally:
        with psycopg.connect(dsn, autocommit=True) as connection:
            connection.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema))
            )


def _store(scope):
    from orchestrator.execution.postgres_assignment_store import (
        PostgresAssignmentStore,
    )

    dsn, schema = scope
    return PostgresAssignmentStore(dsn, schema=schema)


def test_concurrent_coordinators_reserve_idempotently_and_enforce_capacity(
    postgres_scope,
) -> None:
    request = _request()
    nodes = [_node("worker-a", 20), _node("worker-b", 20)]

    def reserve(_index: int):
        with _store(postgres_scope) as store:
            assert store.get_existing(request) is None
            return store.reserve_or_get(request, nodes, "process")

    with ThreadPoolExecutor(max_workers=8) as pool:
        assignments = list(pool.map(reserve, range(8)))

    assert len({item.execution_id for item in assignments}) == 1
    assert len({(item.node_id, item.service_id) for item in assignments}) == 1

    with _store(postgres_scope) as store:
        with pytest.raises(ExecutionConflictError, match="different inputs"):
            store.reserve_or_get(
                replace(request, prompt="changed"),
                nodes,
                "process",
            )
        assert store.loads_by_node() == {assignments[0].node_id: 1}


def test_concurrent_distinct_reservations_do_not_exceed_node_capacity(
    postgres_scope,
) -> None:
    from threading import Barrier

    nodes = [_node("worker-a", capacity=1)]
    requests = [_request(f"capacity-{uuid4().hex}") for _ in range(2)]
    barrier = Barrier(2)

    def reserve(request: ExecutionRequest):
        with _store(postgres_scope) as store:
            assert store.get_existing(request) is None
            barrier.wait()
            try:
                return store.reserve_or_get(request, nodes, "process")
            except NoCapacityError:
                return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        assignments = list(pool.map(reserve, requests))

    accepted = [assignment for assignment in assignments if assignment is not None]
    assert len(accepted) == 1
    with _store(postgres_scope) as store:
        assert store.loads_by_node() == {"worker-a": 1}


def test_restart_preserves_assignment_and_review_outbox(postgres_scope) -> None:
    import psycopg

    first = _store(postgres_scope)
    assignment = first.reserve_or_get(_request(), [_node("worker-a")], "process")
    first.bind_remote_execution_id(assignment.execution_id, "remote-1")
    result = _result()
    first.set_state(assignment.execution_id, "succeeded", result)
    first.resolve_review("repo-postgres-test", "task-1", 1, retry=True)
    pending = first.pending_review("repo-postgres-test", "task-1", 1)
    first.close()

    dsn, schema = postgres_scope
    with psycopg.connect(dsn, autocommit=True) as connection:
        connection.execute(f'SET search_path TO "{schema}"')
        with pytest.raises(psycopg.Error, match="decision is immutable"):
            connection.execute(
                "UPDATE assignment_reviews SET retry=0 "
                "WHERE repo_id='repo-postgres-test' AND task_id='task-1' AND attempt=1"
            )

    with _store(postgres_scope) as reopened:
        restored = reopened.get_by_id(assignment.execution_id)
        assert restored is not None
        assert restored.node_id == assignment.node_id
        assert restored.remote_execution_id == "remote-1"
        assert restored.result == result
        assert reopened.pending_review("repo-postgres-test", "task-1", 1) == pending
        assert reopened.retry_context("repo-postgres-test", "task-1", 2) == (
            True,
            result.commit_sha,
        )


def test_rejected_review_and_invalid_state_leave_database_unchanged(
    postgres_scope,
) -> None:
    with _store(postgres_scope) as store:
        assignment = store.reserve_or_get(_request(), [_node("worker-a")], "process")
        with pytest.raises(RuntimeError, match="not terminal"):
            store.resolve_review("repo-postgres-test", "task-1", 1, retry=True)
        with pytest.raises(ValueError, match="requires a durable result"):
            store.set_state(assignment.execution_id, "succeeded")

        stored = store.get_by_id(assignment.execution_id)
        assert stored is not None and stored.state == "reserved"
        assert store.retry_context("repo-postgres-test", "task-1", 2) == (
            False,
            None,
        )
        assert store.pending_reviews() == []
        with pytest.raises(ValueError, match="unsupported assignment state"):
            store.set_state(assignment.execution_id, "invalid")
        assert store.get_by_id(assignment.execution_id) == stored


def test_failed_outbox_insert_rolls_back_review_decision(postgres_scope) -> None:
    import psycopg

    dsn, schema = postgres_scope
    with _store(postgres_scope) as store:
        assignment = store.reserve_or_get(_request(), [_node("worker-a")], "process")
        store.set_state(assignment.execution_id, "succeeded", _result())
        with psycopg.connect(dsn) as connection:
            connection.execute(f'SET search_path TO "{schema}"')
            connection.execute(
                """CREATE FUNCTION reject_review_outbox() RETURNS trigger AS $$
                    BEGIN RAISE EXCEPTION 'forced outbox failure'; END;
                $$ LANGUAGE plpgsql"""
            )
            connection.execute(
                """CREATE TRIGGER reject_review_outbox
                BEFORE INSERT ON pending_assignment_reviews
                FOR EACH ROW EXECUTE FUNCTION reject_review_outbox()"""
            )

        with pytest.raises(psycopg.Error, match="forced outbox failure"):
            store.resolve_review("repo-postgres-test", "task-1", 1, retry=True)
        assert store.retry_context("repo-postgres-test", "task-1", 2) == (
            False,
            None,
        )
        assert store.pending_reviews() == []


def test_schema_version_is_persisted_and_rejects_future_version(
    postgres_scope,
) -> None:
    import psycopg

    with _store(postgres_scope) as store:
        version = store._conn().execute(
            "SELECT version FROM assignment_schema_version WHERE singleton=1"
        ).fetchone()
        assert version == {"version": 2}

    dsn, schema = postgres_scope
    with psycopg.connect(dsn) as connection:
        connection.execute(f'SET search_path TO "{schema}"')
        connection.execute(
            "UPDATE assignment_schema_version SET version=999 WHERE singleton=1"
        )
    from orchestrator.execution.postgres_assignment_store import (
        PostgresAssignmentStore,
    )

    with pytest.raises(RuntimeError, match="newer than supported"):
        PostgresAssignmentStore(dsn, schema=schema)
