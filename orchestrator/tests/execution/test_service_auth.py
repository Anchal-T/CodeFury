"""Scoped tokens, endpoint rules, and credential resolution (ANC-24).

Endpoint shapes and ``WorkerEndpointCredentials`` live in ``config_models``;
request authentication lives in ``execution/service_auth``.
"""

from __future__ import annotations

import pytest
from orchestrator.config_models import (
    ENV_FULL_TOKEN,
    ENV_READ_TOKEN,
    WorkerEndpointCredentials,
    is_loopback_host,
    validate_worker_endpoint,
)
from orchestrator.execution.service_auth import (
    FULL_SCOPES,
    SCOPE_EXECUTE,
    SCOPE_READ,
    SCOPE_REVIEW,
    ServiceAuthenticator,
    ServiceAuthError,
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


def test_credentials_verify_is_always_on() -> None:
    import ssl

    context = WorkerEndpointCredentials().verify()
    assert isinstance(context, ssl.SSLContext)
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname is True
    with_ca = WorkerEndpointCredentials(
        tls_ca_file=ssl.get_default_verify_paths().cafile
    ).verify()
    assert with_ca.verify_mode == ssl.CERT_REQUIRED


def test_credentials_headers_and_scrub_names() -> None:
    credentials = WorkerEndpointCredentials(token_env="CUSTOM_TOKEN")
    assert credentials.authorization_headers(None) == {}
    assert credentials.authorization_headers("abc") == {
        "Authorization": "Bearer abc"
    }
    assert credentials.env_names_to_scrub() == frozenset(
        {ENV_FULL_TOKEN, ENV_READ_TOKEN, "CUSTOM_TOKEN"}
    )


def test_credentials_token_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    remote = validate_worker_endpoint(
        "https://worker.internal:8765", label="test endpoint"
    )
    loopback = validate_worker_endpoint(
        "http://127.0.0.1:8765", label="test endpoint"
    )
    monkeypatch.delenv(ENV_FULL_TOKEN, raising=False)
    with pytest.raises(ValueError, match="CODEFURY_WORKER_TOKEN"):
        WorkerEndpointCredentials().token_for(remote)
    assert WorkerEndpointCredentials().token_for(loopback) is None

    monkeypatch.setenv(ENV_FULL_TOKEN, "from-env")
    assert WorkerEndpointCredentials().token_for(remote) == "from-env"
    monkeypatch.setenv("CUSTOM_TOKEN", "custom")
    assert (
        WorkerEndpointCredentials(token_env="CUSTOM_TOKEN").token_for(remote)
        == "custom"
    )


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
