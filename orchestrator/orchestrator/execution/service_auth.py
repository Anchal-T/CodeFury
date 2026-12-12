"""Scoped bearer authentication for the Worker Service HTTP boundary.

ANC-24: the coordinator authenticates with static bearer tokens carrying
scopes (``execute``, ``read``, ``review``). Endpoint shapes and credential
resolution live in ``config_models`` (``WorkerEndpoint`` /
``WorkerEndpointCredentials``); this module is only request authentication.
"""

from __future__ import annotations

import hmac
import os
from collections.abc import Collection, Mapping

from orchestrator.config_models import ENV_FULL_TOKEN, ENV_READ_TOKEN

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
