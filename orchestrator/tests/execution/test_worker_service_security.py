"""Adversarial Worker Service tests: scoped auth and body limits (ANC-24)."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from local_executor_support import FakeRunner, make_request
from orchestrator.execution.serialization import execution_request_to_json
from orchestrator.execution.service_auth import (
    FULL_SCOPES,
    SCOPE_READ,
    ServiceAuthenticator,
)
from orchestrator.execution.worker_service import create_app
from test_worker_service import _git, make_service

FULL_TOKEN = "full-secret-token"
READ_TOKEN = "read-secret-token"
SHA = "a" * 40


def _authenticator() -> ServiceAuthenticator:
    return ServiceAuthenticator(
        {FULL_TOKEN: FULL_SCOPES, READ_TOKEN: {SCOPE_READ}}
    )


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def repo(tmp_path: Path, git_init) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    git_init(root)
    (root / "README.md").write_text("init\n", encoding="utf-8")
    _git(["add", "-A"], cwd=root)
    _git(["commit", "-m", "init"], cwd=root)
    return root


@pytest.fixture()
def secured_client(repo: Path):
    runner = FakeRunner()
    executor, worktrees = make_service(repo, runner)
    app = create_app(
        executor,
        worktrees,
        service_id="secured-service",
        authenticator=_authenticator(),
    )
    with TestClient(app) as client:
        yield client, runner


def test_health_is_public_but_everything_else_requires_auth(
    secured_client,
) -> None:
    client, _runner = secured_client
    assert client.get("/health").status_code == 200
    service_headers = {"X-CodeFury-Service-ID": "secured-service"}

    probes = [
        ("GET", f"/bases/{SHA}", service_headers, None),
        ("PUT", f"/bases/{SHA}", service_headers, None),
        ("POST", "/executions", service_headers, {}),
        ("GET", "/executions/some-id", {}, None),
        ("GET", "/executions/some-id/result", {}, None),
        ("GET", "/executions/some-id/bundle", {}, None),
        ("POST", "/executions/some-id/cancel", {}, None),
        (
            "POST",
            "/reviews",
            service_headers,
            {"task_id": "t", "attempt": 1, "retry": False},
        ),
    ]
    for method, path, extra, body in probes:
        response = client.request(method, path, headers=extra, json=body)
        assert response.status_code == 401, (method, path, response.status_code)


def test_wrong_token_is_rejected(secured_client) -> None:
    client, _runner = secured_client
    response = client.get(
        "/executions/whatever", headers=_bearer("not-the-token")
    )
    assert response.status_code == 401


def test_read_token_cannot_execute_or_review(secured_client) -> None:
    client, _runner = secured_client
    headers = {
        **_bearer(READ_TOKEN),
        "X-CodeFury-Service-ID": "secured-service",
    }
    # Read scope passes authentication (404 = unknown execution, not 401/403).
    assert client.get("/executions/nope", headers=headers).status_code == 404
    assert client.get(f"/bases/{SHA}", headers=headers).status_code == 200

    assert client.post("/executions", headers=headers, json={}).status_code == 403
    assert (
        client.put(f"/bases/{SHA}", headers=headers, content=b"x").status_code
        == 403
    )
    assert (
        client.post("/executions/nope/cancel", headers=headers).status_code == 403
    )
    review = client.post(
        "/reviews",
        headers=headers,
        json={"task_id": "t", "attempt": 1, "retry": False},
    )
    assert review.status_code == 403


def test_full_token_passes_auth_and_keeps_identity_fencing(secured_client) -> None:
    client, _runner = secured_client
    headers = {
        **_bearer(FULL_TOKEN),
        "X-CodeFury-Service-ID": "secured-service",
    }
    # Authenticated but unidentified submissions still hit the identity fence.
    response = client.post("/executions", headers=_bearer(FULL_TOKEN), json={})
    assert response.status_code == 409
    # Authenticated review of an unknown task reaches the executor (404).
    response = client.post(
        "/reviews",
        headers=headers,
        json={"task_id": "missing", "attempt": 1, "retry": False},
    )
    assert response.status_code == 404


def test_authenticated_remote_flow_executes_and_reviews(secured_client, repo: Path) -> None:
    client, runner = secured_client
    service_headers = {
        **_bearer(FULL_TOKEN),
        "X-CodeFury-Service-ID": "secured-service",
    }
    worktrees = client.app.state.worker_service.worktrees
    request = make_request(
        worktrees,
        task_id="secured-task",
        worker_timeout_s=runner.timeout,
    )
    payload = execution_request_to_json(replace(request, repo_id="trusted-repo"))
    submitted = client.post("/executions", headers=service_headers, json=payload)
    assert submitted.status_code == 202, submitted.text
    execution_id = submitted.json()["execution_id"]

    read_headers = _bearer(READ_TOKEN)
    deadline = time.monotonic() + 30
    while True:
        result = client.get(
            f"/executions/{execution_id}/result", headers=read_headers
        )
        if result.status_code == 200:
            break
        assert result.status_code == 409, result.text
        if time.monotonic() > deadline:
            pytest.fail("execution did not finish")
        time.sleep(0.05)
    # The read token may inspect the result once the execution finished.
    assert result.json()["state"] in {"succeeded", "failed"}
    bundle = client.get(
        f"/executions/{execution_id}/bundle", headers=read_headers
    )
    assert bundle.status_code in {200, 204}
    # ...but may not cancel or review it.
    assert (
        client.post(
            f"/executions/{execution_id}/cancel", headers=read_headers
        ).status_code
        == 403
    )


def test_request_size_limit_rejects_oversized_bodies(repo: Path) -> None:
    runner = FakeRunner()
    executor, worktrees = make_service(repo, runner)
    app = create_app(
        executor,
        worktrees,
        service_id="sized-service",
        authenticator=_authenticator(),
        max_request_bytes=128,
        max_bundle_bytes=4096,
    )
    with TestClient(app) as client:
        headers = {
            **_bearer(FULL_TOKEN),
            "X-CodeFury-Service-ID": "sized-service",
        }
        oversized = client.post(
            "/executions",
            headers=headers,
            json={"blob": "x" * 512},
        )
        assert oversized.status_code == 413
        # Bundle uploads get the larger limit, so the same body is not a 413
        # there (it fails later as an invalid bundle instead).
        bundle_response = client.put(
            f"/bases/{SHA}", headers=headers, content=b"x" * 512
        )
        assert bundle_response.status_code != 413


def test_bundle_size_limit_is_tighter_than_general_limit(repo: Path) -> None:
    runner = FakeRunner()
    executor, worktrees = make_service(repo, runner)
    app = create_app(
        executor,
        worktrees,
        service_id="sized-service",
        authenticator=_authenticator(),
        max_request_bytes=1_000_000,
        max_bundle_bytes=64,
    )
    with TestClient(app) as client:
        headers = {
            **_bearer(FULL_TOKEN),
            "X-CodeFury-Service-ID": "sized-service",
        }
        response = client.put(
            f"/bases/{SHA}", headers=headers, content=b"x" * 512
        )
        assert response.status_code == 413


def test_disabled_authenticator_keeps_development_behaviour(repo: Path) -> None:
    runner = FakeRunner()
    executor, worktrees = make_service(repo, runner)
    app = create_app(executor, worktrees, service_id="dev-service")
    with TestClient(app) as client:
        assert client.get("/executions/nope").status_code == 404
