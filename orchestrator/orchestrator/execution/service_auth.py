"""Scoped service authentication and endpoint rules for the Worker Service.

ANC-24 minimum cloud boundary: the coordinator authenticates to the Worker
Service with a static bearer token carrying scopes (``execute``, ``read``,
``review``). Plain HTTP is accepted only for loopback development; every
non-loopback endpoint must be HTTPS with standard certificate verification.
This module is the single place those rules live so the client, the node
registry, and the config loader cannot drift apart.
"""

from __future__ import annotations

import hmac
import os
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

ENV_FULL_TOKEN = "CODEFURY_WORKER_TOKEN"
ENV_READ_TOKEN = "CODEFURY_WORKER_READ_TOKEN"

SCOPE_EXECUTE = "execute"
SCOPE_READ = "read"
SCOPE_REVIEW = "review"
FULL_SCOPES = frozenset({SCOPE_EXECUTE, SCOPE_READ, SCOPE_REVIEW})


class ServiceAuthError(Exception):
    """Authentication/authorization failure mapped to an HTTP status."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class WorkerEndpoint:
    scheme: str
    hostname: str
    port: int

    @property
    def is_loopback(self) -> bool:
        return is_loopback_host(self.hostname)

    @property
    def requires_authentication(self) -> bool:
        """Non-loopback endpoints (any scheme left) must carry credentials."""
        return not self.is_loopback


def is_loopback_host(hostname: str | None) -> bool:
    return hostname is not None and hostname.lower() in LOOPBACK_HOSTS


def validate_worker_endpoint(base_url: str, *, label: str) -> WorkerEndpoint:
    """Validate a Worker Service origin under the ANC-24 transport rules.

    HTTPS is accepted for any host. HTTP is accepted only for loopback
    hosts. Credentials in the URL, paths beyond the root, queries, and
    fragments are rejected so configuration stays a plain origin.
    """
    try:
        parsed = urlsplit(base_url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as err:
        raise ValueError(f"{label} must be a valid worker endpoint URL") from err
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or hostname is None:
        raise ValueError(f"{label} must use http or https with a hostname")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{label} must not include credentials")
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        raise ValueError(
            f"{label} must be an origin URL without a path, query, or fragment"
        )
    if scheme == "http" and not is_loopback_host(hostname):
        raise ValueError(
            f"{label} must use HTTPS for non-loopback hosts; "
            "plain HTTP is restricted to loopback development"
        )
    if port is None:
        port = 443 if scheme == "https" else 80
    return WorkerEndpoint(scheme=scheme, hostname=hostname.lower(), port=port)


def httpx_verify(
    *, tls_verify: bool = True, tls_ca_file: str | Path | None = None
) -> bool | str:
    """Resolve the httpx ``verify`` argument; disabling verification is refused."""
    if tls_verify is not True:
        raise ValueError(
            "TLS certificate verification must not be disabled; "
            "provide a CA bundle via tls_ca_file instead"
        )
    if tls_ca_file is not None:
        return str(tls_ca_file)
    return True


def resolve_named_token(env_name: str | None) -> str | None:
    """Return the stripped token named by ``env_name`` or ``None`` when unset."""
    if not env_name:
        return None
    value = os.environ.get(env_name, "").strip()
    return value or None


def require_remote_token(token: str | None, *, env_name: str) -> str:
    """Return ``token`` or fail fast naming the environment variable to set."""
    if token:
        return token
    raise ValueError(
        f"worker endpoint requires service authentication: set {env_name} "
        f"in the coordinator environment"
    )


def resolve_endpoint_token(
    base_url: str, *, auth_token_env: str | None
) -> str | None:
    """Resolve a node's service token from its configured environment variable.

    Unnamed variables fall back to ``CODEFURY_WORKER_TOKEN``. Non-loopback
    endpoints require a token and fail fast naming the variable to set;
    loopback endpoints may run unauthenticated in development mode (an
    authenticated server simply rejects the request with 401).
    """
    endpoint = validate_worker_endpoint(base_url, label="worker endpoint")
    env_name = auth_token_env or ENV_FULL_TOKEN
    token = resolve_named_token(env_name)
    if endpoint.requires_authentication:
        return require_remote_token(token, env_name=env_name)
    return token


class ServiceAuthenticator:
    """Static bearer tokens mapped to scopes, compared in constant time."""

    def __init__(self, tokens: Mapping[str, Collection[str]]) -> None:
        merged: dict[str, set[str]] = {}
        for token, scopes in tokens.items():
            cleaned = token.strip()
            if not cleaned:
                raise ValueError("service tokens must be nonempty")
            merged.setdefault(cleaned, set()).update(scopes)
        self._tokens = tuple(
            (token, frozenset(scopes)) for token, scopes in merged.items()
        )

    @classmethod
    def from_env(
        cls, environ: Mapping[str, str] | None = None
    ) -> ServiceAuthenticator:
        """Build from ``CODEFURY_WORKER_TOKEN`` / ``CODEFURY_WORKER_READ_TOKEN``."""
        source = os.environ if environ is None else environ
        tokens: dict[str, set[str]] = {}
        full = source.get(ENV_FULL_TOKEN, "").strip()
        if full:
            tokens.setdefault(full, set()).update(FULL_SCOPES)
        read_only = source.get(ENV_READ_TOKEN, "").strip()
        if read_only:
            tokens.setdefault(read_only, set()).add(SCOPE_READ)
        return cls(tokens)

    @property
    def enabled(self) -> bool:
        return bool(self._tokens)

    def authenticate(self, authorization: str | None) -> frozenset[str] | None:
        """Return the scopes for a bearer header, or ``None`` when invalid."""
        if not authorization:
            return None
        parts = authorization.split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
            return None
        presented = parts[1].strip().encode("utf-8", "surrogateescape")
        for token, scopes in self._tokens:
            if hmac.compare_digest(
                presented, token.encode("utf-8", "surrogateescape")
            ):
                return scopes
        return None

    def require(self, authorization: str | None, scope: str) -> None:
        """Authorize ``scope``; a disabled authenticator is loopback dev mode."""
        if not self.enabled:
            return
        scopes = self.authenticate(authorization)
        if scopes is None:
            raise ServiceAuthError(401, "missing or invalid service credentials")
        if scope not in scopes:
            raise ServiceAuthError(
                403, f"service credentials do not allow {scope} actions"
            )
