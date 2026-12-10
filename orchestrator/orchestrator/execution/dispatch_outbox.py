"""Durable dispatch-intent records for the PostgreSQL transactional outbox."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

DispatchState = Literal[
    "PENDING", "CLAIMED", "ACKNOWLEDGED", "RETRY_WAIT", "UNKNOWN", "REJECTED"
]

EVENT_TYPE_EXECUTION_DISPATCH = "execution_dispatch"


class StaleDispatchClaimError(RuntimeError):
    """A dispatcher no longer holds the current claim generation for an event."""


def dispatch_idempotency_key(repo_id: str, task_id: str, attempt: int) -> str:
    return f"{repo_id}\x1f{task_id}\x1f{attempt}"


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
    state: str
    claim_owner: str | None
    claim_generation: int
    claim_expires_at: datetime | None
    delivery_attempts: int
    available_at: datetime | None
    created_at: datetime | None
    updated_at: datetime | None
    acknowledged_at: datetime | None
    last_error: str | None
    error_kind: str | None


@dataclass(frozen=True)
class DispatchClaim:
    """One dispatcher's temporary ownership of an outbox event."""

    event: StoredDispatchEvent
    owner: str
    generation: int


@dataclass(frozen=True)
class DeliveryOutcome:
    state: str
    event: StoredDispatchEvent | None = None
    assignment_id: str | None = None
    remote_execution_id: str | None = None
    error: BaseException | None = None
    error_kind: str | None = None
    message: str | None = None
