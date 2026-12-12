"""RemoteExecutor and NodeRegistry transport security tests (ANC-24)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from orchestrator.config_models import (
    WorkerEndpointCredentials,
    WorkerNodeConfig,
)
from orchestrator.execution.executor import ExecutionRequest
from orchestrator.execution.node_registry import NodeRegistry
from orchestrator.execution.remote_executor import (
    RemoteExecutionError,
    RemoteExecutor,
)
from orchestrator.execution.worktree_manager import WorktreeManager

SHA = "b" * 40
TOKEN_ENV = "TEST_WORKER_TOKEN"


class _FakeClient:
    """Minimal httpx.Client stand-in recording calls and replying via handler."""

    def __init__(
        self, handler: Callable[[str, str, dict[str, Any]], httpx.Response]
    ) -> None:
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


def _executor(
    tmp_path: Path, client: _FakeClient | None, **overrides: Any
) -> RemoteExecutor:
    kwargs: dict[str, Any] = {
        "base_url": "http://127.0.0.1:8765",
        "worktrees": WorktreeManager(tmp_path, tmp_path / "ws"),
        "repo_id": str(tmp_path.resolve()),
        "worker_timeout_s": 60,
    }
    if client is not None:
        kwargs["client"] = client
    kwargs.update(overrides)
    return RemoteExecutor(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"base_url": "http://worker.internal:8765"}, "HTTPS for non-loopback"),
        (
            {"base_url": "https://worker.internal:8765"},
            "requires service authentication",
        ),
        (
            {"base_url": "https://user@worker.internal:8765"},
            "must not include credentials",
        ),
    ],
)
def test_insecure_remote_configuration_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, Any],
    message: str,
) -> None:
    monkeypatch.delenv("CODEFURY_WORKER_TOKEN", raising=False)
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    client = _FakeClient(lambda *_: httpx.Response(200, json={}))
    with pytest.raises(ValueError, match=message.replace("+", "\\+")):
        _executor(tmp_path, client, **kwargs)


def test_injected_client_cannot_bypass_tls_for_remote_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(TOKEN_ENV, "secret-token")
    client = _FakeClient(lambda *_: httpx.Response(200, json={}))
    with pytest.raises(ValueError, match="pre-built HTTP clients"):
        _executor(
            tmp_path,
            client,
            base_url="https://worker.internal:8765",
            credentials=WorkerEndpointCredentials(token_env=TOKEN_ENV),
        )


def test_https_with_credentials_and_ca_file_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ssl

    monkeypatch.setenv(TOKEN_ENV, "secret-token")
    executor = _executor(
        tmp_path,
        None,
        base_url="https://worker.internal:8765",
        credentials=WorkerEndpointCredentials(
            token_env=TOKEN_ENV,
            tls_ca_file=ssl.get_default_verify_paths().cafile,
        ),
    )
    assert executor.base_url == "https://worker.internal:8765"
    executor.shutdown()


def _happy_handler(
    method: str, path: str, kwargs: dict[str, Any]
) -> httpx.Response:
    if path == "/health":
        return httpx.Response(200, json={"service_id": "svc-1"})
    if path.startswith("/bases/"):
        return httpx.Response(200, json={"present": True})
    if path == "/executions":
        return httpx.Response(
            202, json={"execution_id": "exec-1", "state": "queued"}
        )
    return httpx.Response(404, json={"detail": "unexpected"})


def _token_credentials() -> WorkerEndpointCredentials:
    return WorkerEndpointCredentials(token_env=TOKEN_ENV)


def test_authorization_header_is_sent_when_token_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(TOKEN_ENV, "secret-token")
    client = _FakeClient(_happy_handler)
    executor = _executor(tmp_path, client, credentials=_token_credentials())
    handle = executor.submit(_request(tmp_path))
    assert handle.execution_id == "exec-1"
    submit_call = next(c for c in client.calls if c[1] == "/executions")
    assert submit_call[2]["headers"]["Authorization"] == "Bearer secret-token"
    health_call = client.calls[0]
    assert (
        health_call[2].get("headers", {}).get("Authorization")
        == "Bearer secret-token"
    )


def test_no_authorization_header_in_loopback_development(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    monkeypatch.delenv("CODEFURY_WORKER_TOKEN", raising=False)
    client = _FakeClient(_happy_handler)
    executor = _executor(tmp_path, client)
    executor.submit(_request(tmp_path))
    for _method, _path, kwargs in client.calls:
        assert "Authorization" not in (kwargs.get("headers") or {})


def test_401_is_a_credentials_error_not_a_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(TOKEN_ENV, "bad-token")

    def handler(method: str, path: str, kwargs: dict[str, Any]) -> httpx.Response:
        if path == "/executions":
            return httpx.Response(
                401, json={"detail": "missing or invalid service credentials"}
            )
        return _happy_handler(method, path, kwargs)

    client = _FakeClient(handler)
    executor = _executor(tmp_path, client, credentials=_token_credentials())
    with pytest.raises(RemoteExecutionError, match="rejected credentials"):
        executor.submit(_request(tmp_path))


def test_error_details_are_redacted_before_reaching_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(TOKEN_ENV, "t")

    def handler(method: str, path: str, kwargs: dict[str, Any]) -> httpx.Response:
        if path == "/executions":
            return httpx.Response(
                500, json={"detail": "boom token=supersecretvalue Bearer abc123"}
            )
        return _happy_handler(method, path, kwargs)

    client = _FakeClient(handler)
    executor = _executor(
        tmp_path,
        client,
        credentials=_token_credentials(),
        max_request_attempts=1,
    )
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


def test_registry_rejects_injected_client_for_remote_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(TOKEN_ENV, "node-secret")
    node = WorkerNodeConfig(
        "worker-remote",
        "https://worker.internal:8765",
        auth_token_env=TOKEN_ENV,
    )
    client = httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={}))
    )
    with pytest.raises(ValueError, match="pre-built HTTP clients"):
        NodeRegistry([node], client=client)


def test_registry_rejects_https_node_without_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CODEFURY_WORKER_TOKEN", raising=False)
    node = WorkerNodeConfig("worker-remote", "https://worker.internal:8765")
    with pytest.raises(ValueError, match="requires service authentication"):
        NodeRegistry([node])
