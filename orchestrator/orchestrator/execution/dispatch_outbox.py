"""Durable dispatch-intent records for the PostgreSQL transactional outbox."""

from __future__ import annotations

import json
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from orchestrator.execution.execution_store_models import canonical_request
from orchestrator.execution.executor import ExecutionConflictError, ExecutionRequest
from orchestrator.execution.serialization import execution_request_from_json

if TYPE_CHECKING:
    from orchestrator.execution.assignment_store import StoredAssignment
    from orchestrator.execution.node_registry import WorkerNodeStatus

DispatchState = Literal[
    "PENDING", "CLAIMED", "ACKNOWLEDGED", "RETRY_WAIT", "UNKNOWN", "REJECTED"
]
DispatchErrorKind = Literal["conflict", "request", "superseded", "unknown"]

EVENT_TYPE_EXECUTION_DISPATCH = "execution_dispatch"


class StaleDispatchClaimError(RuntimeError):
    """A dispatcher no longer holds the current claim generation for an event."""


def dispatch_idempotency_key(repo_id: str, task_id: str, attempt: int) -> str:
    return f"{repo_id}\x1f{task_id}\x1f{attempt}"


def request_identity_without_prompt(request: ExecutionRequest) -> ExecutionRequest:
    """Return the request with prompt blanked for replay-identity comparison."""
    return replace(request, prompt="")


@dataclass(frozen=True)
class StoredDispatchEvent:
    event_id: str
    event_type: str
    idempotency_key: str
    repo_id: str
    task_id: str
    attempt: int
    immutable_payload: str
    payload_hash: str
    effective_payload: str | None
    effective_payload_hash: str | None
    assignment_id: str | None
    node_id: str | None
    base_url: str | None
    service_id: str | None
    remote_execution_id: str | None
    state: DispatchState
    claim_owner: str | None
    claim_generation: int
    claim_expires_at: datetime | None
    delivery_attempts: int
    available_at: datetime | None
    created_at: datetime | None
    updated_at: datetime | None
    acknowledged_at: datetime | None
    last_error: str | None
    error_kind: DispatchErrorKind | None


@dataclass(frozen=True)
class DispatchClaim:
    """One dispatcher's temporary ownership of an outbox event."""

    event: StoredDispatchEvent
    owner: str
    generation: int


@dataclass(frozen=True)
class DeliveryOutcome:
    state: DispatchState
    event: StoredDispatchEvent | None = None
    assignment_id: str | None = None
    remote_execution_id: str | None = None
    error: BaseException | None = None
    error_kind: DispatchErrorKind | None = None
    message: str | None = None


@runtime_checkable
class DispatchOutbox(Protocol):
    """Persistence contract the dispatcher and executor depend on."""

    def prepare_intent(self, request: ExecutionRequest) -> StoredDispatchEvent: ...

    def get_event(self, event_id: str) -> StoredDispatchEvent | None: ...

    def event_for_request(
        self, request: ExecutionRequest
    ) -> StoredDispatchEvent | None: ...

    def claim_available(
        self, owner: str, *, repo_id: str, limit: int = 10, lease_s: float = 120.0
    ) -> list[DispatchClaim]: ...

    def claim_specific(
        self, event_id: str, owner: str, *, lease_s: float = 120.0
    ) -> DispatchClaim | None: ...

    def reserve_and_bind(
        self,
        claim: DispatchClaim,
        candidates: Sequence[WorkerNodeStatus],
        runtime: str,
        *,
        excluded_nodes: Collection[str] = frozenset(),
    ) -> tuple[StoredAssignment, ExecutionRequest]: ...

    def acknowledge(
        self, claim: DispatchClaim, remote_execution_id: str
    ) -> StoredDispatchEvent: ...

    def mark_retry_wait(
        self, claim: DispatchClaim, error: object, *, backoff_s: float
    ) -> None: ...

    def mark_unknown(
        self, claim: DispatchClaim, error: object, *, backoff_s: float
    ) -> None: ...

    def mark_rejected(
        self,
        claim: DispatchClaim,
        error: object,
        *,
        error_kind: DispatchErrorKind,
        release_assignment_id: str | None = None,
    ) -> bool: ...

    def renew_claim(self, claim: DispatchClaim, lease_s: float) -> bool: ...

    def completion_outcome(self, task_id: str, attempt: int) -> str | None: ...


def verified_effective_request(event: StoredDispatchEvent) -> ExecutionRequest:
    """Parse the frozen effective request and re-verify its recorded hash."""
    if event.effective_payload is None:
        raise RuntimeError("bound dispatch event has no effective payload")
    effective = execution_request_from_json(json.loads(event.effective_payload))
    if event.effective_payload_hash is not None:
        _, verified_hash = canonical_request(effective)
        if verified_hash != event.effective_payload_hash:
            raise ExecutionConflictError(
                "stored effective dispatch payload does not match its hash"
            )
    return effective
