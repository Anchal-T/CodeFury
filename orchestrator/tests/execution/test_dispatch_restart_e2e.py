"""Process-level coordinator restart recovery for the dispatch outbox.

A separate coordinator subprocess prepares + binds a dispatch, submits it
to a real Worker Service process, and dies after acceptance but before
persisting the remote handle. A fresh coordinator subprocess must recover
the same execution (same remote id, one physical worker start) instead of
launching a duplicate.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DSN = os.environ.get("TEST_POSTGRES_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="TEST_POSTGRES_DSN is not configured")

_COORDINATOR_SCRIPT = r'''
import json
import os
import sys
from pathlib import Path

mode, dsn, schema, base_url, repo_root, base_sha, python_bin, out_path = sys.argv[1:9]

from orchestrator.execution.distributed_executor import DistributedExecutor
from orchestrator.execution.postgres_assignment_store import PostgresAssignmentStore
from orchestrator.execution.postgres_dispatch_outbox import PostgresDispatchOutbox
from orchestrator.execution.executor import ExecutionRequest
from orchestrator.execution.worktree_manager import WorktreeManager

request = ExecutionRequest(
    repo_id=repo_root,
    task_id="restart-task",
    attempt=1,
    base_sha=base_sha,
    prompt="write the output file",
    test_command=(python_bin, "-c", "pass"),
    worker_timeout_s=60,
    test_timeout_s=30,
    commit_message="worker(restart-task): write",
)
worktrees = WorktreeManager(Path(repo_root), Path(repo_root).parent / "coord-workspaces")
assignments = PostgresAssignmentStore(dsn, schema=schema)
outbox = PostgresDispatchOutbox(assignments)


def build_executor():
    from orchestrator.config_models import WorkerNodeConfig

    return DistributedExecutor(
        nodes=(WorkerNodeConfig("worker-a", base_url),),
        worktrees=worktrees,
        repo_id=repo_root,
        runtime="process",
        assignment_db=Path(repo_root).parent / "assignments.db",
        assignment_store=assignments,
        owns_assignment_store=False,
        dispatch_outbox=outbox,
        dispatcher_id=f"coordinator-{mode}",
        worker_timeout_s=60,
    )


if mode == "crash":
    from orchestrator.config_models import WorkerNodeConfig
    from orchestrator.execution.node_registry import NodeRegistry
    from orchestrator.execution.remote_executor import RemoteExecutor

    event = outbox.prepare_intent(request)
    claim = outbox.claim_specific(event.event_id, "coordinator-crash", lease_s=120)
    assert claim is not None
    node = WorkerNodeConfig("worker-a", base_url)
    registry = NodeRegistry((node,), timeout_s=5)
    remote = RemoteExecutor(
        base_url=base_url, worktrees=worktrees, repo_id=repo_root, worker_timeout_s=60
    )
    assignment, effective = outbox.reserve_and_bind(claim, registry.probe(), "process")
    handle = remote.submit(effective, expected_service_id=assignment.service_id)
    print(handle.execution_id, flush=True)
    os._exit(3)
elif mode == "recover":
    connection = assignments.raw_connection()
    with assignments.lock:
        # Simulate the crashed dispatcher's claim lease lapsing before the
        # restarted coordinator reconciles.
        connection.execute(
            "UPDATE dispatch_outbox SET available_at=clock_timestamp(), "
            "claim_expires_at=clock_timestamp() - INTERVAL '1 second' "
            "WHERE state='CLAIMED'"
        )
    executor = build_executor()
    outcomes = executor.reconcile_dispatch_outbox()
    handle = executor.submit(request)
    result = executor.wait(handle)
    event = outbox.event_for_request(request)
    payload = {
        "reconcile": [o.state for o in outcomes],
        "remote_id": event.remote_execution_id if event else None,
        "state": result.state,
        "event_state": event.state if event else None,
    }
    Path(out_path).write_text(json.dumps(payload), encoding="utf-8")
    executor.shutdown()
else:
    raise SystemExit(f"unknown mode {mode}")
'''


def _wait_until(ready: Callable[[], bool], message: str, timeout_s: float = 60) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if ready():
            return
        time.sleep(0.1)
    pytest.fail(message)


def _git(args: list[str], cwd: Path) -> None:
    proc = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, shell=False)
    assert proc.returncode == 0, proc.stderr


@contextmanager
def _service(client: httpx.Client, python_bin: str, repo: Path, config: Path) -> Iterator[subprocess.Popen]:
    log_path = config.with_suffix(".log")
    with log_path.open("w+", encoding="utf-8") as log:
        with subprocess.Popen(
            [
                python_bin, "-m", "orchestrator.execution.worker_service",
                "--repo-root", str(repo),
                "--repo-id", str(repo.resolve()),
                "--config", str(config),
                "--port", str(client.base_url.port),
            ],
            cwd=PROJECT_ROOT / "orchestrator",
            stdout=log,
            stderr=subprocess.STDOUT,
        ) as process:
            def healthy() -> bool:
                if process.poll() is not None:
                    log.seek(0)
                    pytest.fail(f"Worker Service exited before startup:\n{log.read()}")
                try:
                    response = client.get("/health")
                except httpx.TransportError:
                    return False
                if response.status_code != 200:
                    return False
                client.headers["X-CodeFury-Service-ID"] = response.json()["service_id"]
                return True

            try:
                _wait_until(healthy, "Worker Service did not become healthy", timeout_s=30)
                yield process
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=10)


def test_coordinator_crash_after_acceptance_recovers_same_execution(
    tmp_path: Path, git_init, python_bin: str
) -> None:
    psycopg = pytest.importorskip("psycopg")
    from psycopg import sql

    schema = f"anc10r_{uuid4().hex}"
    with psycopg.connect(DSN, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))

    repo = tmp_path / "repo"
    git_init(repo)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(["add", "README.md"], cwd=repo)
    _git(["commit", "-m", "base"], cwd=repo)
    base_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True, check=True, shell=False
    ).stdout.strip()

    counter = tmp_path / "starts.txt"
    release = tmp_path / "release"
    worker_script = (
        "import time\n"
        "from pathlib import Path\n"
        f"Path({str(counter)!r}).open('a').write('started\\n')\n"
        f"while not Path({str(release)!r}).exists():\n"
        "    time.sleep(0.05)\n"
        "Path('output.txt').write_text('done')\n"
    )
    config = tmp_path / "worker.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "execution": {
                    "runtime": "process",
                    "worker_command": [python_bin, "-c", worker_script],
                    "worker_timeout_s": 60,
                },
                "paths": {"workspaces": str(tmp_path / "service-workspaces")},
            }
        ),
        encoding="utf-8",
    )

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"

    script_path = tmp_path / "coordinator.py"
    script_path.write_text(_COORDINATOR_SCRIPT, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "orchestrator")}

    def run_coordinator(mode: str, out_name: str, timeout_s: float = 90) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                python_bin, str(script_path), mode, DSN, schema, base_url,
                str(repo.resolve()), base_sha, python_bin, str(tmp_path / out_name),
            ],
            cwd=PROJECT_ROOT / "orchestrator",
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            shell=False,
        )

    try:
        with httpx.Client(base_url=base_url, timeout=5, trust_env=False) as client:
            with _service(client, python_bin, repo, config):
                crashed = run_coordinator("crash", "crash.json")
                assert crashed.returncode == 3, crashed.stderr
                original_remote_id = crashed.stdout.strip().splitlines()[-1].strip()
                assert original_remote_id
                _wait_until(
                    lambda: counter.is_file() and counter.read_text().count("started") == 1,
                    "worker did not start exactly once in first coordinator",
                )

                recover = subprocess.Popen(
                    [
                        python_bin, str(script_path), "recover", DSN, schema, base_url,
                        str(repo.resolve()), base_sha, python_bin, str(tmp_path / "recover.json"),
                    ],
                    cwd=PROJECT_ROOT / "orchestrator",
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                try:
                    _wait_until(
                        lambda: counter.read_text().count("started") == 1,
                        "duplicate worker start detected during recovery",
                        timeout_s=10,
                    )
                    time.sleep(2)
                    assert counter.read_text().count("started") == 1
                finally:
                    release.touch()
                stdout, stderr = recover.communicate(timeout=90)
                assert recover.returncode == 0, stderr

        payload = json.loads((tmp_path / "recover.json").read_text(encoding="utf-8"))
        assert payload["state"] == "succeeded", payload
        assert payload["event_state"] == "ACKNOWLEDGED"
        assert payload["remote_id"] == original_remote_id
        assert payload["reconcile"] == ["ACKNOWLEDGED"]
        assert counter.read_text().count("started") == 1
    finally:
        release.touch()
        with psycopg.connect(DSN, autocommit=True) as connection:
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
