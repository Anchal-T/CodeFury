"""Shared harness and doubles for the dispatch dispatcher test suites."""

from __future__ import annotations

import os
import threading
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
    ExecutionRequest,
    ExecutionRequestError,
    ExecutionResult,
)
from orchestrator.execution.node_registry import WorkerNodeStatus
from orchestrator.execution.postgres_assignment_store import PostgresAssignmentStore
from orchestrator.execution.postgres_dispatch_outbox import PostgresDispatchOutbox
from orchestrator.memory.postgres_store import PostgresStateStore

DSN = os.environ.get("TEST_POSTGRES_DSN")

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
        self.commit_sha = "e" * 40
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
                diff_ref="branch", commit_sha=self.commit_sha,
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


