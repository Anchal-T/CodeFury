"""Scoped service authentication, endpoint rules, and redaction (ANC-24)."""

from __future__ import annotations

import pytest
from orchestrator.execution.redaction import redact_secrets
from orchestrator.execution.service_auth import (
    ENV_FULL_TOKEN,
    ENV_READ_TOKEN,
    FULL_SCOPES,
    SCOPE_EXECUTE,
    SCOPE_READ,
    SCOPE_REVIEW,
    ServiceAuthenticator,
    ServiceAuthError,
    httpx_verify,
    is_loopback_host,
    resolve_endpoint_token,
    validate_worker_endpoint,
)


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8765",
        "http://localhost:8765",
        "http://[::1]:8765",
        "https://127.0.0.1:8765",
        "https://worker.internal:8765",
        "https://worker.internal",
    ],
)
def test_valid_worker_endpoints(url: str) -> None:
    endpoint = validate_worker_endpoint(url, label="test endpoint")
    assert endpoint.port in {80, 443, 8765}


@pytest.mark.parametrize(
    "url",
    [
        "http://worker.internal:8765",
        "http://192.168.1.10:8765",
        "http://127.0.0.2:8765",
        "ftp://127.0.0.1:8765",
        "https://user:secret@worker.internal:8765",
        "https://worker.internal:8765/prefix",
        "https://worker.internal:8765?x=1",
        "https://worker.internal:99999",
        "worker.internal:8765",
        "",
    ],
)
def test_insecure_or_malformed_worker_endpoints_are_rejected(url: str) -> None:
    with pytest.raises(ValueError):
        validate_worker_endpoint(url, label="test endpoint")


def test_loopback_detection() -> None:
    assert is_loopback_host("LOCALHOST")
    assert is_loopback_host("::1")
    assert not is_loopback_host("127.0.0.2")
    assert not is_loopback_host("localhost.evil")
    assert not is_loopback_host(None)


def test_tls_verification_cannot_be_disabled() -> None:
    with pytest.raises(ValueError, match="must not be disabled"):
        httpx_verify(tls_verify=False)
    assert httpx_verify() is True
    assert httpx_verify(tls_ca_file="/tmp/ca.pem") == "/tmp/ca.pem"


def test_authenticator_scopes_and_failures() -> None:
    auth = ServiceAuthenticator(
        {"full-token": FULL_SCOPES, "read-token": {SCOPE_READ}}
    )
    assert auth.enabled
    assert auth.authenticate("Bearer full-token") == FULL_SCOPES
    assert auth.authenticate("bearer read-token") == frozenset({SCOPE_READ})
    assert auth.authenticate("Bearer wrong") is None
    assert auth.authenticate("full-token") is None
    assert auth.authenticate(None) is None
    assert auth.authenticate("Bearer ") is None

    auth.require("Bearer read-token", SCOPE_READ)
    with pytest.raises(ServiceAuthError) as raised:
        auth.require("Bearer read-token", SCOPE_EXECUTE)
    assert raised.value.status_code == 403
    with pytest.raises(ServiceAuthError) as raised:
        auth.require(None, SCOPE_READ)
    assert raised.value.status_code == 401
    with pytest.raises(ServiceAuthError):
        auth.require("Bearer nope", SCOPE_REVIEW)


def test_non_ascii_bearer_value_is_rejected_not_raised() -> None:
    auth = ServiceAuthenticator({"full-token": FULL_SCOPES})
    assert auth.authenticate("Bearer töken-üñïcode") is None
    with pytest.raises(ServiceAuthError) as raised:
        auth.require("Bearer töken-üñïcode", SCOPE_READ)
    assert raised.value.status_code == 401


def test_disabled_authenticator_is_development_mode() -> None:
    auth = ServiceAuthenticator({})
    assert not auth.enabled
    auth.require(None, SCOPE_EXECUTE)  # must not raise


def test_empty_configured_token_is_rejected() -> None:
    with pytest.raises(ValueError, match="nonempty"):
        ServiceAuthenticator({"  ": FULL_SCOPES})


def test_authenticator_from_env_reads_scoped_tokens() -> None:
    auth = ServiceAuthenticator.from_env(
        {ENV_FULL_TOKEN: "full-token", ENV_READ_TOKEN: "read-token"}
    )
    assert auth.authenticate("Bearer full-token") == FULL_SCOPES
    assert auth.authenticate("Bearer read-token") == frozenset({SCOPE_READ})
    assert not ServiceAuthenticator.from_env({}).enabled


def test_same_token_in_both_env_slots_gets_full_scopes() -> None:
    auth = ServiceAuthenticator.from_env(
        {ENV_FULL_TOKEN: "shared", ENV_READ_TOKEN: "shared"}
    )
    assert auth.authenticate("Bearer shared") == FULL_SCOPES


def test_resolve_endpoint_token_requires_auth_for_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_FULL_TOKEN, raising=False)
    with pytest.raises(ValueError, match="CODEFURY_WORKER_TOKEN"):
        resolve_endpoint_token(
            "https://worker.internal:8765", auth_token_env=None
        )
    monkeypatch.setenv(ENV_FULL_TOKEN, "from-env")
    assert (
        resolve_endpoint_token(
            "https://worker.internal:8765", auth_token_env=None
        )
        == "from-env"
    )
    monkeypatch.setenv("CUSTOM_TOKEN", "custom")
    assert (
        resolve_endpoint_token(
            "https://worker.internal:8765", auth_token_env="CUSTOM_TOKEN"
        )
        == "custom"
    )


def test_resolve_endpoint_token_allows_loopback_development(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(ENV_FULL_TOKEN, raising=False)
    assert (
        resolve_endpoint_token("http://127.0.0.1:8765", auth_token_env=None)
        is None
    )


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("Authorization: Bearer abc123def", "abc123def"),
        ("token=hunter2", "hunter2"),
        ("password: hunter2", "hunter2"),
        ("api_key=AKIAIOSFODNN7EXAMPLE", "AKIAIOSFODNN7EXAMPLE"),
        ("CODEFURY_WORKER_TOKEN=supersecretvalue", "supersecretvalue"),
        ("connect postgres://user:p4ss@db.internal/x", "p4ss"),
        ("-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----", "abc"),
    ],
)
def test_redact_secrets_masks_secret_shapes(text: str, secret: str) -> None:
    redacted = redact_secrets(text)
    assert secret not in redacted
    assert "***" in redacted


def test_redact_secrets_leaves_ordinary_text_alone() -> None:
    text = "execution failed after 3 attempts for task worker-1"
    assert redact_secrets(text) == text
