"""Hard-stop the Worker Service while a real runtime still owns an attempt."""

from __future__ import annotations

import socket
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
import yaml
from local_executor_support import _git, make_request
from orchestrator.execution.executor import ExecutionRequest
from orchestrator.execution.serialization import execution_request_to_json
from orchestrator.execution.worktree_manager import WorktreeManager

PROJECT_ROOT = Path(__file__).resolve().parents[3]
WORKER_IMAGE = "codefury-worker:container-test"
WORKER_SCRIPT = """
import time
from pathlib import Path

Path("worker-started").touch()
for _ in range(800):
    if Path("worker-release").exists():
        Path("worker-exited").touch()
        break
    time.sleep(0.05)
"""


def _wait_until(ready: Callable[[], bool], message: str) -> None:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if ready():
            return
        time.sleep(0.05)
    pytest.fail(message)


@pytest.fixture
def worktrees(tmp_path: Path, git_init) -> WorktreeManager:
    repo = tmp_path / "worker-repo"
    git_init(repo)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(["add", "README.md"], cwd=repo)
    _git(["commit", "-m", "base"], cwd=repo)
    return WorktreeManager(repo, tmp_path / "workspaces")


@contextmanager
def _service(
    client: httpx.Client, python_bin: str, worktrees: WorktreeManager, config: Path
) -> Iterator[subprocess.Popen]:
    with config.with_suffix(".log").open("w+", encoding="utf-8") as log:
        with subprocess.Popen(
            [
                python_bin,
                "-m",
                "orchestrator.execution.worker_service",
                "--repo-root",
                str(worktrees.repo_root),
                "--repo-id",
                str(worktrees.repo_root.resolve()),
                "--config",
                str(config),
                "--port",
                str(client.base_url.port),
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
                _wait_until(healthy, "Worker Service did not become healthy")
                yield process
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=10)


@pytest.fixture
def client() -> Iterator[httpx.Client]:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    with httpx.Client(
        base_url=f"http://127.0.0.1:{port}", timeout=2, trust_env=False
    ) as client:
        yield client


def _config(worktrees: WorktreeManager, runtime: str, executable: str) -> Path:
    config = worktrees.repo_root.parent / "worker.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "execution": {
                    "runtime": runtime,
                    "worker_command": [executable, "-c", WORKER_SCRIPT],
                    "worker_timeout_s": 60,
                    "docker": {"image": WORKER_IMAGE},
                },
                "paths": {"workspaces": str(worktrees.workspaces_dir)},
            }
        ),
        encoding="utf-8",
    )
    return config


def _submit(
    client: httpx.Client, request: ExecutionRequest, expected_status: int = 202
) -> httpx.Response:
    response = client.post("/executions", json=execution_request_to_json(request))
    assert response.status_code == expected_status, response.text
    return response


def _assert_interrupted(client: httpx.Client, execution_id: str) -> None:
    response = client.get(f"/executions/{execution_id}/result")
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["execution_id"] == execution_id
    assert result["state"] == "failed"
    assert "Infrastructure interruption" in result["error"]


def test_process_crash_blocks_review_and_retry_across_restarts(
    client: httpx.Client, worktrees: WorktreeManager, python_bin: str
) -> None:
    config = _config(worktrees, "process", python_bin)
    request = make_request(worktrees, worker_timeout_s=60)
    workspace = worktrees.worktree_path(request.task_id)
    started = workspace / "worker-started"
    release = workspace / "worker-release"
    try:
        with _service(client, python_bin, worktrees, config):
            execution_id = _submit(client, request).json()["execution_id"]
            _wait_until(started.is_file, "Process worker did not start")

        for _ in range(2):
            with _service(client, python_bin, worktrees, config):
                _assert_interrupted(client, execution_id)
                assert _submit(client, request).json()["execution_id"] == execution_id
                review = client.post(
                    "/reviews",
                    json={"task_id": request.task_id, "attempt": 1, "retry": True},
                )
                assert review.status_code == 409, review.text
                assert "cleanup is still pending" in review.json()["detail"]
                _submit(client, replace(request, attempt=2), expected_status=409)
                assert started.is_file()

        release.touch()
        _wait_until(
            (workspace / "worker-exited").is_file,
            "The original worker did not survive the service crash",
        )
    finally:
        if workspace.is_dir():
            release.touch()


def _docker(
    *args: str, check: bool = True, timeout: int = 15
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, check=check, timeout=timeout
    )


def _execution_containers(execution_id: str) -> list[str]:
    return _docker(
        "ps",
        "-aq",
        "--no-trunc",
        "--filter",
        f"label=io.codefury.execution_id={execution_id}",
    ).stdout.splitlines()


@pytest.mark.slow
@pytest.mark.docker
def test_docker_crash_removes_owned_container_and_preserves_other_service(
    client: httpx.Client, worktrees: WorktreeManager, python_bin: str
) -> None:
    try:
        daemon = _docker("info", "--format", "{{.ServerVersion}}", check=False)
    except FileNotFoundError:
        pytest.skip("Docker CLI unavailable")
    if daemon.returncode != 0:
        pytest.skip(f"Docker daemon unavailable: {daemon.stderr.strip()}")
    _docker(
        "build",
        "--tag",
        WORKER_IMAGE,
        "--file",
        str(PROJECT_ROOT / "docker" / "worker.Dockerfile"),
        str(PROJECT_ROOT),
        timeout=300,
    )
    config = _config(worktrees, "docker", "python")
    request = make_request(worktrees, worker_timeout_s=60)
    execution_id = None
    unrelated = _docker(
        "run",
        "--detach",
        "--network",
        "none",
        "--label",
        "io.codefury.managed=true",
        "--label",
        f"io.codefury.service_id={uuid4().hex}",
        "--label",
        f"io.codefury.execution_id={uuid4().hex}",
        "--label",
        "io.codefury.task_id=other-task",
        "--label",
        "io.codefury.attempt=1",
        WORKER_IMAGE,
    ).stdout.strip()
    try:
        with _service(client, python_bin, worktrees, config):
            execution_id = _submit(client, request).json()["execution_id"]

            def worker_started() -> bool:
                result = client.get(f"/executions/{execution_id}/result")
                assert result.status_code == 409, result.text
                containers = _execution_containers(execution_id)
                assert len(containers) <= 1
                return bool(containers) and _docker(
                    "exec",
                    containers[0],
                    "test",
                    "-f",
                    "/workspace/worker-started",
                    check=False,
                ).returncode == 0

            _wait_until(worker_started, "Docker worker did not start")
            (owned,) = _execution_containers(execution_id)

        assert _docker(
            "inspect", "--format", "{{.State.Running}}", owned
        ).stdout.strip() == "true"
        with _service(client, python_bin, worktrees, config):
            _assert_interrupted(client, execution_id)
            assert _execution_containers(execution_id) == []
            assert _docker(
                "inspect", "--format", "{{.State.Running}}", unrelated
            ).stdout.strip() == "true"
            review = client.post(
                "/reviews",
                json={"task_id": request.task_id, "attempt": 1, "retry": True},
            )
            assert review.status_code == 204, review.text
    finally:
        owned_leftovers = _execution_containers(execution_id) if execution_id else []
        _docker("rm", "--force", unrelated, *owned_leftovers)
