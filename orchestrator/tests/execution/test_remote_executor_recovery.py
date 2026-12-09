"""Reconnect behavior for explicit unknown RemoteExecutor outcomes."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from local_executor_support import _git, make_request
from orchestrator.execution.executor import (
    ExecutionHandle,
    ExecutionOutcomeUnknownError,
    ExecutionResult,
)
from orchestrator.execution.remote_executor import RemoteExecutor
from orchestrator.execution.serialization import execution_result_to_json
from orchestrator.execution.worktree_manager import WorktreeManager


def _repo(tmp_path: Path, git_init) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    git_init(repo)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(["add", "README.md"], cwd=repo)
    _git(["commit", "-m", "base"], cwd=repo)
    return repo


class RecoveringClient:
    def __init__(self) -> None:
        self.unavailable = False
        self.service_unavailable = False
        self.submissions = 0
        self.state = "running"

    def request(self, method: str, path: str, **_kwargs) -> httpx.Response:
        request = httpx.Request(method, f"http://127.0.0.1{path}")
        if method == "GET" and path == "/health":
            return httpx.Response(
                200, json={"service_id": "stable-service-id"}, request=request
            )
        if self.unavailable and path.startswith("/executions/"):
            raise httpx.ConnectError("service temporarily unavailable", request=request)
        if (
            self.service_unavailable
            and method == "GET"
            and path == "/executions/durable-remote-id"
        ):
            return httpx.Response(
                503,
                json={"detail": "execution finalization outcome is unknown"},
                request=request,
            )
        if (
            self.service_unavailable
            and method == "POST"
            and path == "/executions/durable-remote-id/cancel"
        ):
            return httpx.Response(
                503,
                json={"detail": "execution finalization outcome is unknown"},
                request=request,
            )
        if method == "GET" and path.startswith("/bases/"):
            return httpx.Response(200, json={"present": True}, request=request)
        if method == "POST" and path == "/executions":
            self.submissions += 1
            return httpx.Response(
                202, json={"execution_id": "durable-remote-id"}, request=request
            )
        if method == "GET" and path == "/executions/durable-remote-id":
            return httpx.Response(
                200,
                json={"execution_id": "durable-remote-id", "state": self.state},
                request=request,
            )
        if method == "GET" and path == "/executions/durable-remote-id/result":
            result = ExecutionResult(
                execution_id="durable-remote-id",
                state="succeeded",
                worker_exit_code=0,
                test_exit_code=0,
                worker_timed_out=False,
                test_timed_out=False,
                worker_duration_s=0.1,
                tests_passed=True,
                blocked_marker=False,
                stdout="ok",
                stderr="",
                test_output="passed",
                diff_ref=None,
                commit_sha=None,
            )
            return httpx.Response(
                200, json=execution_result_to_json(result), request=request
            )
        raise AssertionError(f"unexpected request {method} {path}")


def test_wait_returns_unknown_then_reconnects_same_handle_without_resubmit(
    tmp_path: Path, git_init
) -> None:
    repo = _repo(tmp_path, git_init)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    client = RecoveringClient()
    remote = RemoteExecutor(
        base_url="http://127.0.0.1:8765",
        worktrees=worktrees,
        repo_id="trusted-repo",
        worker_timeout_s=10.0,
        poll_interval_s=0.001,
        max_request_attempts=1,
        connection_recovery_deadline_s=0.01,
        max_backoff_s=0.003,
        client=client,  # type: ignore[arg-type]
    )
    request = make_request(worktrees)

    try:
        handle = remote.submit(request)
        client.unavailable = True
        with pytest.raises(ExecutionOutcomeUnknownError) as raised:
            remote.wait(handle)
        assert raised.value.handle == handle
        assert raised.value.execution_id == handle.execution_id

        client.unavailable = False
        client.state = "succeeded"
        result = remote.wait(handle)
        assert result.execution_id == handle.execution_id
        assert result.state == "succeeded"
        assert client.submissions == 1
    finally:
        remote.shutdown()


def test_http_503_unknown_is_bounded_and_same_handle_can_reconnect(
    tmp_path: Path, git_init
) -> None:
    repo = _repo(tmp_path, git_init)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    client = RecoveringClient()
    remote = RemoteExecutor(
        base_url="http://127.0.0.1:8765",
        worktrees=worktrees,
        repo_id="trusted-repo",
        worker_timeout_s=10.0,
        poll_interval_s=0.001,
        max_request_attempts=1,
        connection_recovery_deadline_s=0.01,
        max_backoff_s=0.003,
        client=client,  # type: ignore[arg-type]
    )
    try:
        handle = remote.submit(make_request(worktrees))
        client.service_unavailable = True
        with pytest.raises(ExecutionOutcomeUnknownError) as cancellation:
            remote.cancel(handle)
        assert cancellation.value.handle == handle

        with pytest.raises(ExecutionOutcomeUnknownError) as raised:
            remote.wait(handle)
        assert raised.value.handle == handle
        assert raised.value.execution_id == handle.execution_id

        client.service_unavailable = False
        client.state = "succeeded"
        result = remote.wait(handle)
        assert result.execution_id == handle.execution_id
        assert client.submissions == 1
    finally:
        remote.shutdown()


def test_lost_submit_response_is_unknown_and_carries_exact_request(
    tmp_path: Path, git_init
) -> None:
    repo = _repo(tmp_path, git_init)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")

    class LostSubmitResponse:
        def __init__(self) -> None:
            self.submissions: list[dict] = []

        def request(self, method: str, path: str, **kwargs) -> httpx.Response:
            request = httpx.Request(method, f"http://127.0.0.1{path}")
            if method == "GET" and path == "/health":
                return httpx.Response(
                    200, json={"service_id": "stable-service-id"}, request=request
                )
            if method == "GET" and path.startswith("/bases/"):
                return httpx.Response(200, json={"present": True}, request=request)
            if method == "POST" and path == "/executions":
                self.submissions.append(kwargs["json"])
                raise httpx.ReadTimeout("response lost", request=request)
            raise AssertionError(f"unexpected request {method} {path}")

    client = LostSubmitResponse()
    remote = RemoteExecutor(
        base_url="http://127.0.0.1:8765",
        worktrees=worktrees,
        repo_id="trusted-repo",
        worker_timeout_s=10.0,
        max_request_attempts=2,
        client=client,  # type: ignore[arg-type]
    )
    request = make_request(worktrees)
    try:
        with pytest.raises(ExecutionOutcomeUnknownError) as raised:
            remote.submit(request)
        assert raised.value.handle is None
        assert raised.value.request is not None
        assert raised.value.request.task_id == request.task_id
        assert raised.value.request.attempt == request.attempt
        assert len(client.submissions) == 2
        assert client.submissions[0] == client.submissions[1]
    finally:
        remote.shutdown()


def test_transient_submit_then_conflict_remains_an_unknown_outcome(
    tmp_path: Path, git_init
) -> None:
    repo = _repo(tmp_path, git_init)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")

    class TimeoutThenConflict:
        def __init__(self) -> None:
            self.posts: list[dict] = []

        def request(self, method: str, path: str, **kwargs) -> httpx.Response:
            request = httpx.Request(
                method,
                f"http://127.0.0.1{path}",
                headers=kwargs.get("headers"),
            )
            if method == "GET" and path.startswith("/bases/"):
                return httpx.Response(200, json={"present": True}, request=request)
            if method == "POST" and path == "/executions":
                self.posts.append(kwargs)
                if len(self.posts) == 1:
                    raise httpx.ReadTimeout("first response was lost", request=request)
                return httpx.Response(
                    409,
                    json={"detail": "service identity changed"},
                    request=request,
                )
            raise AssertionError(f"unexpected request {method} {path}")

    client = TimeoutThenConflict()
    remote = RemoteExecutor(
        base_url="http://127.0.0.1:8765",
        worktrees=worktrees,
        repo_id="trusted-repo",
        worker_timeout_s=10.0,
        max_request_attempts=2,
        client=client,  # type: ignore[arg-type]
    )
    try:
        with pytest.raises(ExecutionOutcomeUnknownError) as raised:
            remote.submit(make_request(worktrees), expected_service_id="service-a")
        assert raised.value.handle is None
        assert len(client.posts) == 2
        assert all(
            post["headers"]["X-CodeFury-Service-ID"] == "service-a"
            for post in client.posts
        )
    finally:
        remote.shutdown()


def test_reattach_restores_request_and_review_context_without_http(
    tmp_path: Path, git_init
) -> None:
    repo = _repo(tmp_path, git_init)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")

    class NoHttpClient:
        def request(self, *_args, **_kwargs):
            raise AssertionError("reattach must not make an HTTP request")

    remote = RemoteExecutor(
        base_url="http://127.0.0.1:8765",
        worktrees=worktrees,
        repo_id="trusted-repo",
        worker_timeout_s=10.0,
        client=NoHttpClient(),  # type: ignore[arg-type]
    )
    request = replace(make_request(worktrees), attempt=2)
    handle = ExecutionHandle("known-remote-id")
    previous_sha = "c" * 40
    try:
        remote.reattach(
            handle,
            request,
            retry_authorized=True,
            previous_sha=previous_sha,
        )
        assert remote._requests[handle.execution_id] == replace(
            request, repo_id="trusted-repo"
        )
        assert remote._last_imported_tips[request.task_id] == previous_sha
        assert remote._authorized_retries[request.task_id] == request.attempt
    finally:
        remote.shutdown()
