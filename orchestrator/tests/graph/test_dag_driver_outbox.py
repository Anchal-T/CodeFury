"""DAG/driver integration with the PG dispatch outbox (ANC-10).

A dependency-ready task must be dispatched through the durable outbox in
the real worker pipeline, dependents must wait for the prerequisite merge,
and an expired attempt lease must never publish a report.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import threading
import time
from pathlib import Path
from uuid import uuid4

import pytest

from orchestrator.config_models import WorkerNodeConfig
from orchestrator.contracts import Task
from orchestrator.execution.attempt_heartbeat import AttemptLeaseLostError
from orchestrator.execution.distributed_executor import DistributedExecutor
from orchestrator.execution.executor import (
    ExecutionHandle,
    ExecutionRequest,
    ExecutionResult,
)
from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.node_registry import WorkerNodeStatus
from orchestrator.execution.postgres_assignment_store import PostgresAssignmentStore
from orchestrator.execution.postgres_dispatch_outbox import PostgresDispatchOutbox
from orchestrator.execution.runner import RunnerResult
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.governance.retry_policy import RetryPolicy
from orchestrator.graph.dag_driver import DependencyScheduleDriver
from orchestrator.graph.dependency_scheduler import DependencyScheduler
from orchestrator.graph.worker import run_worker_task
from orchestrator.graph.worker_node import make_worker_runner
from orchestrator.memory.postgres_store import PostgresStateStore

DSN = os.environ.get("TEST_POSTGRES_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="TEST_POSTGRES_DSN is not configured")

_NODE = WorkerNodeConfig("worker-a", "http://127.0.0.1:8101")


def _schema_dsn(schema: str) -> str:
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    base = conninfo_to_dict(DSN)
    base.pop("options", None)
    return make_conninfo(**base, options=f"-c search_path={schema}")


@pytest.fixture
def pg_env():
    psycopg = pytest.importorskip("psycopg")
    from psycopg import sql

    schema = f"anc10g_{uuid4().hex}"
    with psycopg.connect(DSN, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    assignments = PostgresAssignmentStore(DSN, schema=schema)
    state = PostgresStateStore(_schema_dsn(schema))
    state.init_schema()
    try:
        yield schema, assignments, PostgresDispatchOutbox(assignments), state
    finally:
        assignments.close()
        state.close()
        with psycopg.connect(DSN, autocommit=True) as connection:
            connection.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema))
            )


def _git(args: list[str], cwd: Path) -> str:
    proc = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, shell=False)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


class _FileRunner:
    timeout = 60.0

    def run(self, prompt: str, cwd: Path) -> RunnerResult:
        (cwd / "output.txt").write_text(prompt, encoding="utf-8")
        return RunnerResult(0, "worker ok", "", False, 0.1)


class _LocalBackedRemote:
    """RemoteExecutor-shaped adapter over a real LocalExecutor."""

    def __init__(self, local: LocalExecutor) -> None:
        self._local = local
        self.submitted_task_ids: list[str] = []
        self._lock = threading.Lock()

    def submit(self, request: ExecutionRequest, *, expected_service_id: str | None = None):
        with self._lock:
            self.submitted_task_ids.append(request.task_id)
        return self._local.submit(request)

    def status(self, handle: ExecutionHandle):
        return self._local.status(handle)

    def wait(self, handle: ExecutionHandle) -> ExecutionResult:
        return self._local.wait(handle)

    def cancel(self, handle: ExecutionHandle) -> bool:
        return self._local.cancel(handle)

    def resolve_review(self, task_id, attempt, retry=False, *, expected_service_id):
        return None

    def reattach(self, handle, request, *, retry_authorized=False, previous_sha=None):
        return None

    def shutdown(self):
        shutdown = getattr(self._local, "shutdown", None)
        if callable(shutdown):
            shutdown()


class _Registry:
    def probe(self):
        return [self._status()]

    def probe_node(self, node_id: str):
        return self._status()

    def _status(self) -> WorkerNodeStatus:
        return WorkerNodeStatus(
            node_id=_NODE.node_id,
            base_url=_NODE.base_url,
            online=True,
            service_id="service-worker-a",
            supported_runtimes=("process",),
            capacity_slots=4,
            active_executions=0,
        )

    def close(self):
        pass


def _task(task_id: str, dependencies: list[str] | None = None) -> Task:
    return Task(
        id=task_id,
        parent_id="parent",
        level=0,
        goal=f"goal for {task_id}",
        deliverable="output.txt",
        dependencies=list(dependencies or []),
        status="pending",
    )


def test_dependency_ready_tasks_dispatch_through_outbox_and_merge(
    pg_env, tmp_path: Path, git_init, python_bin: str
) -> None:
    _schema, assignments, outbox, state = pg_env
    repo = tmp_path / "repo"
    git_init(repo)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(["add", "README.md"], cwd=repo)
    _git(["commit", "-m", "base"], cwd=repo)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    repo_id = str(repo.resolve())

    local = LocalExecutor(worktrees=worktrees, runner=_FileRunner(), repo_id=repo_id)
    remote = _LocalBackedRemote(local)
    distributed = DistributedExecutor(
        nodes=(_NODE,),
        worktrees=worktrees,
        repo_id=repo_id,
        runtime="process",
        assignment_db=tmp_path / "assignments.db",
        registry=_Registry(),  # type: ignore[arg-type]
        assignment_store=assignments,
        owns_assignment_store=False,
        remote_executors={"worker-a": remote},  # type: ignore[arg-type]
        dispatch_outbox=outbox,
        dispatcher_id="dag-coordinator",
    )
    runner = make_worker_runner(
        store=state,  # type: ignore[arg-type]
        executor=distributed,
        repo_id=repo_id,
        base_sha_provider=worktrees.head_sha,
        worker_timeout_s=60,
        test_command=[python_bin, "-c", "pass"],
        max_workers=2,
    )
    task_a = _task("task-a")
    task_b = _task("task-b", ["task-a"])
    for task in (task_a, task_b):
        state.save_task(task)
    driver = DependencyScheduleDriver(
        DependencyScheduler([task_a, task_b]),
        runner,
        store=state,  # type: ignore[arg-type]
        worktrees=worktrees,
        retry_policy=RetryPolicy(max_worker_retries=2),
        base_sha_provider=worktrees.head_sha,
        review_resolver=distributed.resolve_review,
    )
    try:
        result = asyncio.run(driver.run())
    finally:
        distributed.shutdown()
        remote.shutdown()

    assert set(result.merged) == {"task-a", "task-b"}
    assert remote.submitted_task_ids == ["task-a", "task-b"]
    for task_id in ("task-a", "task-b"):
        request = ExecutionRequest(
            repo_id=repo_id, task_id=task_id, attempt=1, base_sha="a" * 40,
            prompt="", test_command=(), worker_timeout_s=1, test_timeout_s=1,
            commit_message="probe",
        )
        event = outbox.event_for_request(request)
        assert event is not None and event.state == "ACKNOWLEDGED", task_id
        assert event.remote_execution_id is not None
    events = state.schedule_events_for_tasks(["task-a", "task-b"])
    completions = {e["task_id"]: e["outcome"] for e in events if e["event_type"] == "completion"}
    assert completions == {"task-a": "merged", "task-b": "merged"}


class _ExpireLeaseExecutor:
    def __init__(self, schema: str, task_id: str) -> None:
        self._schema = schema
        self._task_id = task_id

    def submit(self, request):
        return ExecutionHandle("exec-1")

    def wait(self, handle):
        psycopg = pytest.importorskip("psycopg")
        with psycopg.connect(_schema_dsn(self._schema), autocommit=True) as connection:
            connection.execute(
                "UPDATE task_attempts SET lease_expires_at=clock_timestamp() "
                "- INTERVAL '1 second' WHERE task_id=%s AND state='leased'",
                (self._task_id,),
            )
        time.sleep(1.2)
        return ExecutionResult(
            execution_id=handle.execution_id, state="succeeded", worker_exit_code=0,
            test_exit_code=0, worker_timed_out=False, test_timed_out=False,
            worker_duration_s=0.1, tests_passed=True, blocked_marker=False,
            stdout="", stderr="", test_output="", diff_ref="branch", commit_sha="f" * 40,
        )


def test_expired_task_lease_cannot_publish_result(pg_env) -> None:
    schema, _assignments, _outbox, state = pg_env
    task_id = f"lease-{uuid4().hex}"
    state.save_task(_task(task_id))
    with pytest.raises(AttemptLeaseLostError):
        run_worker_task(
            _task(task_id),
            store=state,  # type: ignore[arg-type]
            executor=_ExpireLeaseExecutor(schema, task_id),  # type: ignore[arg-type]
            repo_id="repo-lease-test",
            base_sha_provider=lambda: "a" * 40,
            worker_timeout_s=10,
            test_command=["python", "-c", "pass"],
            attempt=1,
            attempt_lease_seconds=2,
        )
    assert state.authoritative_report(task_id) is None
    assert state.count_reports(task_id) == 0
