"""Worker Service API, idempotency, and lost-submit-response tests."""

from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from local_executor_support import FakeRunner, make_request
from orchestrator.execution.base_git_bundle import has_git_commit
from orchestrator.execution.execution_store import ExecutionStore
from orchestrator.execution.executor import (
    ExecutionConflictError,
    ExecutionNotFoundError,
)
from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.remote_executor import RemoteExecutor
from orchestrator.execution.runner import RunnerResult
from orchestrator.execution.serialization import execution_request_to_json
from orchestrator.execution.worker_service import create_app
from orchestrator.execution.worktree_manager import WorktreeManager


def _git(args: list[str], cwd: Path) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, text=True, shell=False
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


@pytest.fixture()
def git_repo(tmp_path: Path, git_init) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    git_init(root)
    (root / "README.md").write_text("init\n", encoding="utf-8")
    _git(["add", "-A"], cwd=root)
    _git(["commit", "-m", "init"], cwd=root)
    return root


def make_service(
    git_repo: Path, runner: FakeRunner
) -> tuple[LocalExecutor, WorktreeManager]:
    worktrees = WorktreeManager(git_repo, git_repo / "service-workspaces")
    executor = LocalExecutor(
        worktrees=worktrees,
        runner=runner,
        repo_id="trusted-repo",
        worker_timeout_s=runner.timeout,
    )
    return executor, worktrees


def _service_headers(client: TestClient) -> dict[str, str]:
    service_id = client.get("/health").json()["service_id"]
    return {"X-CodeFury-Service-ID": service_id}


def wait_for_terminal(client: TestClient, execution_id: str) -> dict[str, str]:
    # Deadline-based guard: a fixed 500x10ms poll budget flakes under
    # full-suite load when an execution includes subprocess + commit work.
    deadline = time.monotonic() + 30
    while True:
        response = client.get(f"/executions/{execution_id}")
        assert response.status_code == 200
        payload = response.json()
        if payload["state"] not in {"queued", "running"}:
            return payload
        if time.monotonic() >= deadline:
            pytest.fail("execution did not finish")
        time.sleep(0.01)


def test_status_reports_queued_running_and_succeeded(
    git_repo: Path, tmp_path: Path, python_bin: str
) -> None:
    started = threading.Event()
    second_started = threading.Event()
    release_first = threading.Event()
    release_second = threading.Event()

    # Event waits are deadlock guards, not timing assertions: under
    # full-suite load the single-worker pool turnaround can exceed 5s.
    def delayed_runner(prompt: str, cwd: Path):
        if prompt == "first":
            started.set()
            assert release_first.wait(timeout=30)
        else:
            second_started.set()
            assert release_second.wait(timeout=30)
        (cwd / "finished.txt").write_text("done\n", encoding="utf-8")
        return RunnerResult(0, "worker ok", "", False, 0.1)

    worktrees = WorktreeManager(git_repo, tmp_path / "service-workspaces")
    runner = FakeRunner(delayed_runner)
    executor = LocalExecutor(
        worktrees=worktrees,
        runner=runner,
        repo_id="trusted-repo",
        worker_timeout_s=runner.timeout,
        max_workers=1,
    )
    first_request = replace(
        make_request(
            worktrees,
            task_id="first",
            prompt="first",
            test_command=(python_bin, "-c", "pass"),
        ),
        repo_id="trusted-repo",
    )
    second_request = replace(
        make_request(
            worktrees,
            task_id="second",
            prompt="second",
            test_command=(python_bin, "-c", "pass"),
        ),
        repo_id="trusted-repo",
    )

    app = create_app(
        executor,
        worktrees,
        service_id="stable-worker-id",
        supported_runtimes=["process"],
        capacity_slots=1,
    )
    try:
        with TestClient(app) as client:
            assert client.get("/health").json() == {
                "status": "ok",
                "service_id": "stable-worker-id",
                "supported_runtimes": ["process"],
                "capacity_slots": 1,
                "active_executions": 0,
            }
            first = client.post(
                "/executions",
                json=execution_request_to_json(first_request),
                headers=_service_headers(client),
            )
            first_id = first.json()["execution_id"]
            assert started.wait(timeout=30)
            assert client.get(f"/executions/{first_id}").json()["state"] == "running"
            assert client.get("/health").json()["active_executions"] == 1

            second = client.post(
                "/executions",
                json=execution_request_to_json(second_request),
                headers=_service_headers(client),
            )
            second_id = second.json()["execution_id"]
            assert client.get(f"/executions/{second_id}").json()["state"] == "queued"
            assert client.get("/health").json()["active_executions"] == 2

            release_first.set()
            assert second_started.wait(timeout=30)
            assert wait_for_terminal(client, first_id)["state"] == "succeeded"
            assert client.get("/health").json()["active_executions"] == 1

            release_second.set()
            assert wait_for_terminal(client, second_id)["state"] == "succeeded"
            assert client.get("/health").json()["active_executions"] == 0
    finally:
        release_first.set()
        release_second.set()
        executor.shutdown()
    assert runner.calls == 2


def test_endpoints_return_status_result_and_bundle(
    git_repo: Path, python_bin: str
) -> None:
    def write_result(_prompt: str, cwd: Path):
        (cwd / "generated.txt").write_text("remote\n", encoding="utf-8")
        return RunnerResult(0, "worker ok", "", False, 0.1)

    runner = FakeRunner(write_result)
    executor, worktrees = make_service(git_repo, runner)
    request = replace(
        make_request(
            worktrees,
            test_command=(
                python_bin,
                "-c",
                "from pathlib import Path; assert Path('generated.txt').read_text() == 'remote\\n'",
            ),
            test_timeout_s=5.0,
        ),
        repo_id="trusted-repo",
    )

    with TestClient(create_app(executor, worktrees)) as client:
        assert client.get("/health").json() == {
            "status": "ok",
            "service_id": "trusted-repo",
            "supported_runtimes": ["process"],
            "capacity_slots": 3,
            "active_executions": 0,
        }
        accepted = client.post(
            "/executions",
            json=execution_request_to_json(request),
            headers=_service_headers(client),
        )
        assert accepted.status_code == 202
        execution_id = accepted.json()["execution_id"]
        assert accepted.json()["state"] in {"queued", "running", "succeeded"}

        status = wait_for_terminal(client, execution_id)
        assert status["state"] == "succeeded"
        first = client.get(f"/executions/{execution_id}/result")
        second = client.get(f"/executions/{execution_id}/result")
        assert first.status_code == second.status_code == 200
        assert first.json() == second.json()
        assert first.json()["tests_passed"] is True
        assert first.json()["changed_files"] == ["generated.txt"]
        assert client.get(f"/executions/{execution_id}/bundle").content.startswith(
            b"# v2 git bundle"
        )

    executor.shutdown()
    assert runner.calls == 1


def test_service_identity_precondition_rejects_before_execution_submit(
    git_repo: Path,
) -> None:
    runner = FakeRunner()
    executor, worktrees = make_service(git_repo, runner)
    request = replace(make_request(worktrees), repo_id="trusted-repo")

    try:
        with TestClient(
            create_app(executor, worktrees, service_id="current-service-id")
        ) as client:
            response = client.post(
                "/executions",
                json=execution_request_to_json(request),
                headers={"X-CodeFury-Service-ID": "stale-service-id"},
            )
            missing_identity = client.post(
                "/executions", json=execution_request_to_json(request)
            )
        assert response.status_code == 409
        assert "identity" in response.json()["detail"]
        assert missing_identity.status_code == 409
        assert "identity" in missing_identity.json()["detail"]
        assert executor.active_executions == 0
        assert runner.calls == 0
    finally:
        executor.shutdown()


def test_remote_executor_synchronizes_a_base_missing_from_the_service(
    git_repo: Path, tmp_path: Path, python_bin: str
) -> None:
    integration_repo = tmp_path / "integration-repo"
    clone = subprocess.run(
        ["git", "clone", "--no-hardlinks", str(git_repo), str(integration_repo)],
        capture_output=True,
        text=True,
        shell=False,
    )
    assert clone.returncode == 0, clone.stderr
    (integration_repo / "merged.txt").write_text("new base\n", encoding="utf-8")
    _git(["add", "merged.txt"], cwd=integration_repo)
    _git(["commit", "-m", "manager merge"], cwd=integration_repo)
    base_sha = _git(["rev-parse", "HEAD"], cwd=integration_repo).strip()

    service_runner = FakeRunner()
    service_executor, service_worktrees = make_service(git_repo, service_runner)
    expected_service_id = "worker-service-for-base-sync"
    app_client = TestClient(
        create_app(
            service_executor,
            service_worktrees,
            service_id=expected_service_id,
        )
    )

    class RecordingClient:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str, str | None]] = []

        def request(self, method: str, url: str, **kwargs):
            headers = kwargs.get("headers") or {}
            self.calls.append((method, url, headers.get("X-CodeFury-Service-ID")))
            return app_client.request(method, url, **kwargs)

    remote_client = RecordingClient()
    orchestrator_worktrees = WorktreeManager(
        integration_repo, tmp_path / "orchestrator-workspaces"
    )
    remote = RemoteExecutor(
        base_url="http://127.0.0.1:8765",
        worktrees=orchestrator_worktrees,
        repo_id="trusted-repo",
        worker_timeout_s=service_runner.timeout,
        poll_interval_s=0.01,
        client=remote_client,  # type: ignore[arg-type]
    )
    request = make_request(
        orchestrator_worktrees,
        base_sha=base_sha,
        test_command=(python_bin, "-c", "pass"),
    )

    try:
        result = remote.wait(remote.submit(request))
        assert result.state == "succeeded"
        assert remote_client.calls[:5] == [
            ("GET", "/health", None),
            ("GET", f"/bases/{base_sha}", expected_service_id),
            ("PUT", f"/bases/{base_sha}", expected_service_id),
            ("GET", f"/bases/{base_sha}", expected_service_id),
            ("POST", "/executions", expected_service_id),
        ]
        assert has_git_commit(git_repo, base_sha)
        assert (
            _git(
                ["rev-parse", f"refs/orchestrator/bases/{base_sha}"], cwd=git_repo
            ).strip()
            == base_sha
        )
        assert (
            _git(["show", "HEAD:merged.txt"], cwd=integration_repo).strip()
            == "new base"
        )
        assert result.commit_sha is not None
        assert (
            _git(["show", f"{result.commit_sha}:output.txt"], cwd=integration_repo)
            == "do the work"
        )
    finally:
        remote.shutdown()
        app_client.close()
        service_executor.shutdown()


@pytest.mark.parametrize("rotate_after", ["health", "base_presence"])
def test_remote_executor_rejects_service_identity_change_during_base_sync(
    git_repo: Path,
    tmp_path: Path,
    python_bin: str,
    rotate_after: str,
) -> None:
    integration_repo = tmp_path / "integration-repo"
    clone = subprocess.run(
        ["git", "clone", "--no-hardlinks", str(git_repo), str(integration_repo)],
        capture_output=True,
        text=True,
        shell=False,
    )
    assert clone.returncode == 0, clone.stderr
    (integration_repo / "base-change.txt").write_text("new base\n", encoding="utf-8")
    _git(["add", "base-change.txt"], cwd=integration_repo)
    _git(["commit", "-m", "manager merge"], cwd=integration_repo)
    base_sha = _git(["rev-parse", "HEAD"], cwd=integration_repo).strip()

    runner = FakeRunner()
    service_executor, service_worktrees = make_service(git_repo, runner)
    app = create_app(
        service_executor,
        service_worktrees,
        service_id="service-before-rotation",
    )
    app_client = TestClient(app)
    service = app.state.worker_service

    class RotatingClient:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str, str | None]] = []

        def request(self, method: str, url: str, **kwargs):
            headers = kwargs.get("headers") or {}
            self.calls.append((method, url, headers.get("X-CodeFury-Service-ID")))
            response = app_client.request(method, url, **kwargs)
            if (rotate_after == "health" and method == "GET" and url == "/health") or (
                rotate_after == "base_presence"
                and method == "GET"
                and url.startswith("/bases/")
            ):
                service.service_id = "service-after-rotation"
            return response

    remote_client = RotatingClient()
    orchestrator_worktrees = WorktreeManager(
        integration_repo, tmp_path / "orchestrator-workspaces"
    )
    remote = RemoteExecutor(
        base_url="http://127.0.0.1:8765",
        worktrees=orchestrator_worktrees,
        repo_id="trusted-repo",
        worker_timeout_s=runner.timeout,
        client=remote_client,  # type: ignore[arg-type]
    )
    request = make_request(
        orchestrator_worktrees,
        base_sha=base_sha,
        test_command=(python_bin, "-c", "pass"),
    )

    expected_calls = [
        ("GET", "/health", None),
        ("GET", f"/bases/{base_sha}", "service-before-rotation"),
    ]
    if rotate_after == "base_presence":
        expected_calls.append(("PUT", f"/bases/{base_sha}", "service-before-rotation"))

    try:
        with pytest.raises(ExecutionConflictError, match="identity"):
            remote.submit(request)
        assert remote_client.calls == expected_calls
        assert not has_git_commit(git_repo, base_sha)
        assert runner.calls == 0
    finally:
        remote.shutdown()
        app_client.close()
        service_executor.shutdown()


def test_base_endpoints_require_current_service_identity_before_git_work(
    git_repo: Path,
) -> None:
    runner = FakeRunner()
    executor, worktrees = make_service(git_repo, runner)
    base_sha = "0" * 40

    try:
        with TestClient(
            create_app(executor, worktrees, service_id="current-service-id")
        ) as client:
            for headers in ({}, {"X-CodeFury-Service-ID": "stale-service-id"}):
                status = client.get(f"/bases/{base_sha}", headers=headers)
                upload = client.put(
                    f"/bases/{base_sha}",
                    content=b"not a git bundle",
                    headers=headers,
                )
                assert status.status_code == 409
                assert "identity" in status.json()["detail"]
                assert upload.status_code == 409
                assert "identity" in upload.json()["detail"]
        assert runner.calls == 0
    finally:
        executor.shutdown()


def test_duplicate_submission_reuses_execution_and_rejects_changed_request(
    git_repo: Path, python_bin: str
) -> None:
    runner = FakeRunner()
    executor, worktrees = make_service(git_repo, runner)
    request = replace(
        make_request(
            worktrees, test_command=(python_bin, "-c", "pass"), test_timeout_s=5.0
        ),
        repo_id="trusted-repo",
    )
    app = create_app(executor, worktrees)

    with TestClient(app) as client:
        first = client.post(
            "/executions",
            json=execution_request_to_json(request),
            headers=_service_headers(client),
        )
        second = client.post(
            "/executions",
            json=execution_request_to_json(request),
            headers=_service_headers(client),
        )
        changed = replace(
            request, test_command=(python_bin, "-c", "raise SystemExit(1)")
        )
        conflict = client.post(
            "/executions",
            json=execution_request_to_json(changed),
            headers=_service_headers(client),
        )
        assert first.status_code == second.status_code == 202
        assert first.json()["execution_id"] == second.json()["execution_id"]
        assert conflict.status_code == 409
        wait_for_terminal(client, first.json()["execution_id"])
        assert (
            client.get(f"/executions/{first.json()['execution_id']}/result").status_code
            == 200
        )

    executor.shutdown()
    assert runner.calls == 1


def test_review_identity_missing_execution_and_idempotent_decision(
    git_repo: Path, tmp_path: Path, python_bin: str
) -> None:
    runner = FakeRunner()
    worktrees = WorktreeManager(git_repo, tmp_path / "service-workspaces")
    store = ExecutionStore(tmp_path / "worker.db")
    executor = LocalExecutor(
        worktrees=worktrees,
        runner=runner,
        repo_id="trusted-repo",
        worker_timeout_s=runner.timeout,
        execution_store=store,
    )
    service_id = store.service_id
    request = replace(
        make_request(
            worktrees, test_command=(python_bin, "-c", "pass"), test_timeout_s=5.0
        ),
        repo_id="trusted-repo",
    )
    try:
        with TestClient(
            create_app(executor, worktrees, service_id=service_id)
        ) as client:
            remote = RemoteExecutor(
                base_url="http://127.0.0.1:8765",
                worktrees=worktrees,
                repo_id="trusted-repo",
                worker_timeout_s=runner.timeout,
                client=client,
            )
            accepted = client.post(
                "/executions",
                json=execution_request_to_json(request),
                headers={"X-CodeFury-Service-ID": service_id},
            )
            assert accepted.status_code == 202
            execution_id = accepted.json()["execution_id"]
            assert wait_for_terminal(client, execution_id)["state"] == "succeeded"

            with pytest.raises(ExecutionConflictError, match="identity"):
                remote.resolve_review(
                    request.task_id,
                    request.attempt,
                    retry=True,
                    expected_service_id="stale-service-id",
                )
            assert store.review_decision("trusted-repo", request.task_id, 1) is None

            missing_header = client.post(
                "/reviews",
                json={"task_id": request.task_id, "attempt": 1, "retry": True},
            )
            assert missing_header.status_code == 409
            with pytest.raises(ExecutionNotFoundError, match="not found"):
                remote.resolve_review(
                    "missing-task", 1, retry=True, expected_service_id=service_id
                )

            remote.resolve_review(
                request.task_id,
                request.attempt,
                retry=True,
                expected_service_id=service_id,
            )
            remote.resolve_review(
                request.task_id,
                request.attempt,
                retry=True,
                expected_service_id=service_id,
            )
            assert store.review_decision("trusted-repo", request.task_id, 1) is True
            remote.shutdown()
    finally:
        executor.shutdown()
        store.close()


def test_lost_submit_response_retries_same_idempotent_request(
    git_repo: Path, python_bin: str
) -> None:
    runner = FakeRunner()
    executor, worktrees = make_service(git_repo, runner)
    app_client = TestClient(create_app(executor, worktrees))

    class LostFirstResponse:
        def __init__(self) -> None:
            self.lost = False

        def request(self, method: str, url: str, **kwargs):
            response = app_client.request(method, url, **kwargs)
            if method == "POST" and url == "/executions" and not self.lost:
                self.lost = True
                raise httpx.ReadTimeout(
                    "response lost after acceptance",
                    request=httpx.Request(method, "http://localhost/executions"),
                )
            return response

    request = make_request(
        worktrees, test_command=(python_bin, "-c", "pass"), test_timeout_s=5.0
    )
    remote = RemoteExecutor(
        base_url="http://127.0.0.1:8765",
        worktrees=worktrees,
        repo_id="trusted-repo",
        worker_timeout_s=runner.timeout,
        poll_interval_s=0.01,
        max_request_attempts=2,
        client=LostFirstResponse(),  # type: ignore[arg-type]
    )
    try:
        handle = remote.submit(request)
        result = remote.wait(handle)
        assert result.state == "succeeded"
    finally:
        remote.shutdown()
        app_client.close()
        executor.shutdown()
    assert runner.calls == 1
