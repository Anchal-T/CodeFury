"""Claim and transition operations for the PostgreSQL dispatch outbox.

Mixin extracted from PostgresDispatchOutbox: SKIP LOCKED claims with
generation fencing, claim renewal, atomic remote-handle bind+ack, and
conditional state transitions. Every transition is generation-checked so
only the current claimant may modify its event.
"""

from __future__ import annotations

import json

from orchestrator.execution.dispatch_outbox import (
    DispatchClaim,
    StaleDispatchClaimError,
    StoredDispatchEvent,
)
from orchestrator.execution.execution_store_models import TERMINAL_STATES
from orchestrator.execution.executor import ExecutionConflictError
from orchestrator.execution.postgres_assignment_store import PostgresAssignmentStore
from orchestrator.execution.serialization import execution_result_from_json


def _error_text(exc_or_message: object) -> str:
    return str(exc_or_message)[:500]


class DispatchTransitionOperations:
    """Claim/transition operations sharing the assignment connection."""

    def __init__(self, assignment_store: PostgresAssignmentStore) -> None:
        self._assignments = assignment_store

    def claim_available(
        self, owner: str, *, limit: int = 10, lease_s: float = 120.0
    ) -> list[DispatchClaim]:
        connection = self._assignments.raw_connection()
        with self._assignments.lock, connection.transaction():
            rows = connection.execute(
                "SELECT * FROM dispatch_outbox WHERE "
                "(state IN ('PENDING', 'RETRY_WAIT', 'UNKNOWN') "
                " AND available_at <= clock_timestamp()) "
                "OR (state = 'CLAIMED' AND claim_expires_at <= clock_timestamp()) "
                "ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT %s",
                (limit,),
            ).fetchall()
            return [self._claim_row(connection, row, owner, lease_s) for row in rows]

    def claim_specific(
        self, event_id: str, owner: str, *, lease_s: float = 120.0,
        ignore_due: bool = True,
    ) -> DispatchClaim | None:
        connection = self._assignments.raw_connection()
        due = "" if ignore_due else " AND available_at <= clock_timestamp()"
        with self._assignments.lock, connection.transaction():
            row = connection.execute(
                "SELECT * FROM dispatch_outbox WHERE event_id=%s AND ("
                f"(state IN ('PENDING', 'RETRY_WAIT', 'UNKNOWN'){due}) "
                "OR (state = 'CLAIMED' AND claim_expires_at <= clock_timestamp())) "
                "FOR UPDATE SKIP LOCKED",
                (event_id,),
            ).fetchone()
            if row is None:
                return None
            return self._claim_row(connection, row, owner, lease_s)

    def _claim_row(self, connection, row, owner: str, lease_s: float) -> DispatchClaim:
        updated = connection.execute(
            "UPDATE dispatch_outbox SET state='CLAIMED', claim_owner=%s, "
            "claim_generation=claim_generation + 1, "
            "claim_expires_at=clock_timestamp() + (%s * INTERVAL '1 second'), "
            "updated_at=clock_timestamp() WHERE event_id=%s "
            "AND claim_generation=%s RETURNING *",
            (owner, lease_s, row["event_id"], row["claim_generation"]),
        ).fetchone()
        assert updated is not None
        event = _from_row(updated)
        return DispatchClaim(event=event, owner=owner, generation=event.claim_generation)

    # -- Transitions (current claimant only) -------------------------------

    def acknowledge(
        self, claim: DispatchClaim, remote_execution_id: str
    ) -> StoredDispatchEvent:
        """Bind the remote handle to the assignment and ACK atomically."""
        if not remote_execution_id:
            raise ValueError("remote execution ID must be nonempty")
        with self._assignments.shared_transaction() as connection:
            row = self._claimed_row(connection, claim)
            if row["assignment_id"] is None:
                raise RuntimeError("cannot acknowledge an unbound dispatch event")
            assignment = connection.execute(
                "SELECT * FROM distributed_assignments WHERE execution_id=? "
                "FOR UPDATE",
                (row["assignment_id"],),
            ).fetchone()
            assert assignment is not None
            existing_remote = assignment["remote_execution_id"]
            if existing_remote is not None and existing_remote != remote_execution_id:
                raise ExecutionConflictError(
                    "assignment is already bound to a different remote execution ID"
                )
            if assignment["state"] in TERMINAL_STATES:
                if existing_remote != remote_execution_id or not assignment["result_json"]:
                    raise ExecutionConflictError(
                        "cannot acknowledge a terminal assignment as unsubmitted"
                    )
                result = execution_result_from_json(
                    json.loads(assignment["result_json"])
                )
                if result.execution_id != remote_execution_id:
                    raise ExecutionConflictError(
                        "terminal result execution ID does not match remote "
                        "execution ID"
                    )
            if existing_remote is None:
                connection.execute(
                    "UPDATE distributed_assignments SET remote_execution_id=?, "
                    "state=CASE WHEN state IN ('reserved', 'unknown') "
                    "THEN 'queued' ELSE state END, updated_at=? "
                    "WHERE execution_id=?",
                    (
                        remote_execution_id,
                        self._assignments._utc_now(),
                        row["assignment_id"],
                    ),
                )
            cursor = connection.execute(
                "UPDATE dispatch_outbox SET state='ACKNOWLEDGED', "
                "remote_execution_id=?, acknowledged_at=clock_timestamp(), "
                "claim_expires_at=NULL, updated_at=clock_timestamp() "
                "WHERE event_id=? AND claim_owner=? AND claim_generation=? "
                "AND state='CLAIMED'",
                (
                    remote_execution_id,
                    claim.event.event_id,
                    claim.owner,
                    claim.generation,
                ),
            )
            if cursor.rowcount != 1:
                raise StaleDispatchClaimError(
                    f"dispatch claim for event {claim.event.event_id!r} is stale"
                )
            updated = connection.execute(
                "SELECT * FROM dispatch_outbox WHERE event_id=?",
                (claim.event.event_id,),
            ).fetchone()
            assert updated is not None
            return _from_row(updated)

    def mark_retry_wait(self, claim: DispatchClaim, error: object, *, backoff_s: float) -> None:
        self._mark(claim, "RETRY_WAIT", error, None, backoff_s)

    def mark_unknown(self, claim: DispatchClaim, error: object, *, backoff_s: float) -> None:
        self._mark(claim, "UNKNOWN", error, "unknown", backoff_s)

    def mark_rejected(
        self, claim: DispatchClaim, error: object, *, error_kind: str,
        release_assignment_id: str | None = None,
    ) -> bool:
        """Mark REJECTED; optionally release a never-submitted reservation."""
        released = False
        with self._assignments.shared_transaction() as connection:
            self._claimed_row(connection, claim)
            if release_assignment_id is not None:
                cursor = connection.execute(
                    "DELETE FROM distributed_assignments WHERE execution_id=? "
                    "AND state IN ('reserved', 'unknown') "
                    "AND remote_execution_id IS NULL",
                    (release_assignment_id,),
                )
                released = cursor.rowcount == 1
            cursor = connection.execute(
                "UPDATE dispatch_outbox SET state='REJECTED', last_error=?, "
                "error_kind=?, claim_expires_at=NULL, updated_at=clock_timestamp() "
                "WHERE event_id=? AND claim_owner=? AND claim_generation=? "
                "AND state='CLAIMED'",
                (
                    _error_text(error), error_kind, claim.event.event_id,
                    claim.owner, claim.generation,
                ),
            )
            if cursor.rowcount != 1:
                raise StaleDispatchClaimError(
                    f"dispatch claim for event {claim.event.event_id!r} is stale"
                )
        return released

    def _mark(self, claim, state, error, error_kind, backoff_s) -> None:
        with self._assignments.shared_transaction() as connection:
            cursor = connection.execute(
                "UPDATE dispatch_outbox SET state=?, last_error=?, error_kind=?, "
                "delivery_attempts=delivery_attempts + 1, claim_expires_at=NULL, "
                "available_at=clock_timestamp() + (? * INTERVAL '1 second'), "
                "updated_at=clock_timestamp() "
                "WHERE event_id=? AND claim_owner=? AND claim_generation=? "
                "AND state='CLAIMED'",
                (
                    state, _error_text(error), error_kind, backoff_s,
                    claim.event.event_id, claim.owner, claim.generation,
                ),
            )
            if cursor.rowcount != 1:
                raise StaleDispatchClaimError(
                    f"dispatch claim for event {claim.event.event_id!r} is stale"
                )

    # -- Reads --------------------------------------------------------------


    def renew_claim(self, claim: DispatchClaim, lease_s: float) -> bool:
        """Extend the current claim; False when the claim is no longer ours."""
        connection = self._assignments.raw_connection()
        with self._assignments.lock:
            cursor = connection.execute(
                "UPDATE dispatch_outbox "
                "SET claim_expires_at=clock_timestamp() + (%s * INTERVAL '1 second') "
                "WHERE event_id=%s AND claim_owner=%s AND claim_generation=%s "
                "AND state='CLAIMED'",
                (lease_s, claim.event.event_id, claim.owner, claim.generation),
            )
        return cursor.rowcount == 1

    # -- Helpers ------------------------------------------------------------

    def _claimed_row(self, connection, claim: DispatchClaim):
        row = connection.execute(
            "SELECT * FROM dispatch_outbox WHERE event_id=? FOR UPDATE",
            (claim.event.event_id,),
        ).fetchone()
        if (
            row is None
            or row["state"] != "CLAIMED"
            or row["claim_owner"] != claim.owner
            or int(row["claim_generation"]) != claim.generation
        ):
            raise StaleDispatchClaimError(
                f"dispatch claim for event {claim.event.event_id!r} is stale"
            )
        return row


def dispatch_event_from_row(row) -> StoredDispatchEvent:
    return StoredDispatchEvent(
        event_id=row["event_id"],
        event_type=row["event_type"],
        idempotency_key=row["idempotency_key"],
        repo_id=row["repo_id"],
        task_id=row["task_id"],
        attempt=int(row["attempt"]),
        immutable_payload=row["immutable_payload"],
        payload_hash=row["payload_hash"],
        effective_payload=row["effective_payload"],
        effective_payload_hash=row["effective_payload_hash"],
        assignment_id=row["assignment_id"],
        node_id=row["node_id"],
        base_url=row["base_url"],
        service_id=row["service_id"],
        remote_execution_id=row["remote_execution_id"],
        state=row["state"],
        claim_owner=row["claim_owner"],
        claim_generation=int(row["claim_generation"]),
        claim_expires_at=row["claim_expires_at"],
        delivery_attempts=int(row["delivery_attempts"]),
        available_at=row["available_at"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        acknowledged_at=row["acknowledged_at"],
        last_error=row["last_error"],
        error_kind=row["error_kind"],
    )


# Internal alias used by the operations above.
_from_row = dispatch_event_from_row
