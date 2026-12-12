"""RemoteExecutor and NodeRegistry transport security tests (ANC-24)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from orchestrator.config_models import WorkerNodeConfig
from orchestrator.execution.executor import ExecutionRequest
from orchestrator.execution.node_registry import NodeRegistry
from orchestrator.execution.remote_executor import (
    RemoteExecutionError,
    RemoteExecutor,
)
from orchestrator.execution.worktree_manager import WorktreeManager

SHA = "b" * 40


class _FakeClient:
    """Minimal httpx.Client stand-in recording calls and replying via handler."""

    def __init__(self, handler: Callable[[str, str, dict[str, Any]], httpx.Response]) -> None:
        self.handler = handler
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        self.calls.append((method, path, kwargs))
        return self.handler(method, path, kwargs)


def _request(repo_root: Path) -> ExecutionRequest:
    return ExecutionRequest(
        repo_id=str(repo_root.resolve()),
        task_id="task-1",
        attempt=1,
        base_sha=SHA,
        prompt="do the work",
        test_command=("python", "-c", "pass"),
        worker_timeout_s=60,
        test_timeout_s=10,
        commit_message="worker(task-1): do the work",
    )


def _executor(tmp_path: Path, client: _FakeClient, **overrides: Any) -> RemoteExecutor:
    return RemoteExecutor(
        base_url=overrides.pop("base_url", "http://127.0.0.1:8765"),
        worktrees=WorktreeManager(tmp_path, tmp_path / "ws"),
        repo_id=str(tmp_path.resolve()),
        worker_timeout_s=60,
        client=client,  # type: ignore[arg-type]
        **overrides,
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"base_url": "http://worker.internal:8765"}, "HTTPS for non-loopback"),
        (
            {"base_url": "https://worker.internal:8765"},
            "requires service authentication",
        ),
        (
            {"base_url": "https://user@worker.internal:8765", "auth_token": "t"},
            "must not include credentials",
        ),
        ({"tls_verify": False}, "must not be disabled"),
    ],
)
def test_insecure_remote_configuration_is_rejected(
    tmp_path: Path, kwargs: dict[str, Any], message: str
) -> None:
    client = _FakeClient(lambda *_: httpx.Response(200, json={}))
    with pytest.raises(ValueError, match=message.replace("+", "\\+")):
        _executor(tmp_path, client, **kwargs)


def test_https_with_token_and_ca_file_is_accepted(tmp_path: Path) -> None:
    client = _FakeClient(lambda *_: httpx.Response(200, json={}))
    executor = _executor(
        tmp_path,
        client,
        base_url="https://worker.internal:8765",
        auth_token="secret-token",
        tls_ca_file="/tmp/ca.pem",
    )
    assert executor.base_url == "https://worker.internal:8765"


def _happy_handler(method: str, path: str, kwargs: dict[str, Any]) -> httpx.Response:
    if path == "/health":
        return httpx.Response(200, json={"service_id": "svc-1"})
    if path.startswith("/bases/"):
        return httpx.Response(200, json={"present": True})
    if path == "/executions":
        return httpx.Response(202, json={"execution_id": "exec-1", "state": "queued"})
    return httpx.Response(404, json={"detail": "unexpected"})


def test_authorization_header_is_sent_when_token_configured(tmp_path: Path) -> None:
    client = _FakeClient(_happy_handler)
    executor = _executor(tmp_path, client, auth_token="secret-token")
    handle = executor.submit(_request(tmp_path))
    assert handle.execution_id == "exec-1"
    submit_call = next(c for c in client.calls if c[1] == "/executions")
    assert submit_call[2]["headers"]["Authorization"] == "Bearer secret-token"
    health_call = client.calls[0]
    assert health_call[2].get("headers", {}).get("Authorization") == "Bearer secret-token"


def test_no_authorization_header_in_loopback_development(tmp_path: Path) -> None:
    client = _FakeClient(_happy_handler)
    executor = _executor(tmp_path, client)
    executor.submit(_request(tmp_path))
    for _method, _path, kwargs in client.calls:
        assert "Authorization" not in (kwargs.get("headers") or {})


def test_401_is_a_credentials_error_not_a_retry(tmp_path: Path) -> None:
    def handler(method: str, path: str, kwargs: dict[str, Any]) -> httpx.Response:
        if path == "/executions":
            return httpx.Response(
                401, json={"detail": "missing or invalid service credentials"}
            )
        return _happy_handler(method, path, kwargs)

    client = _FakeClient(handler)
    executor = _executor(tmp_path, client, auth_token="bad-token")
    with pytest.raises(RemoteExecutionError, match="rejected credentials"):
        executor.submit(_request(tmp_path))


def test_error_details_are_redacted_before_reaching_logs(tmp_path: Path) -> None:
    def handler(method: str, path: str, kwargs: dict[str, Any]) -> httpx.Response:
        if path == "/executions":
            return httpx.Response(
                500, json={"detail": "boom token=supersecretvalue Bearer abc123"}
            )
        return _happy_handler(method, path, kwargs)

    client = _FakeClient(handler)
    executor = _executor(tmp_path, client, auth_token="t", max_request_attempts=1)
    with pytest.raises(Exception) as raised:
        executor.submit(_request(tmp_path))
    chain = ""
    error: BaseException | None = raised.value
    while error is not None:
        chain += f"{error} "
        error = error.__cause__
    assert "supersecretvalue" not in chain
    assert "abc123" not in chain
    assert "***" in chain


def test_registry_probes_https_node_with_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NODE_TOKEN", "node-secret")
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(dict(request.headers))
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "service_id": "svc-https",
                "supported_runtimes": ["process"],
                "capacity_slots": 2,
                "active_executions": 0,
            },
        )

    node = WorkerNodeConfig(
        "worker-remote",
        "https://worker.internal:8765",
        auth_token_env="NODE_TOKEN",
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    status = NodeRegistry([node], client=client).probe()[0]
    assert status.online is True
    assert seen.get("authorization") == "Bearer node-secret"


def test_registry_rejects_https_node_without_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CODEFURY_WORKER_TOKEN", raising=False)
    node = WorkerNodeConfig("worker-remote", "https://worker.internal:8765")
    with pytest.raises(ValueError, match="requires service authentication"):
        NodeRegistry([node])
