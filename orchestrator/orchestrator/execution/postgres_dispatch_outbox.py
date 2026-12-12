"""PostgreSQL transactional outbox for durable execution dispatch.

Stage A (``prepare_intent``) records the schedule dispatch event and the
immutable dispatch intent in one transaction. Stage B
(``reserve_and_bind``) reserves the worker assignment and binds the intent
to it in one transaction on the assignment store's connection. Dispatchers
claim rows with ``FOR UPDATE SKIP LOCKED`` plus a claim generation, so only
the current claimant may acknowledge (``acknowledge``) or transition
(``mark_*``) an event. No transaction here spans an external call.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Sequence
from dataclasses import replace
from uuid import uuid4

from orchestrator.execution.assignment_store import StoredAssignment
from orchestrator.execution.dispatch_outbox import (
    EVENT_TYPE_EXECUTION_DISPATCH,
    DispatchClaim,
    StaleDispatchClaimError,
    StoredDispatchEvent,
    dispatch_idempotency_key,
)
from orchestrator.execution.execution_store_models import canonical_request
from orchestrator.execution.executor import (
    ExecutionConflictError,
    ExecutionRequest,
)
from orchestrator.execution.node_registry import WorkerNodeStatus
from orchestrator.execution.postgres_dispatch_transitions import (
    DispatchTransitionOperations,
    dispatch_event_from_row as _from_row,
)
from orchestrator.execution.serialization import execution_request_from_json
from orchestrator.memory import schedule_persistence


class PostgresDispatchOutbox(DispatchTransitionOperations):
    """Outbox persistence sharing the PostgreSQL assignment connection."""


    def prepare_intent(self, request: ExecutionRequest) -> StoredDispatchEvent:
        """Atomically record the dispatch schedule event and intent once."""
        payload, payload_hash = canonical_request(request)
        key = dispatch_idempotency_key(request.repo_id, request.task_id, request.attempt)
        with self._assignments.shared_transaction() as connection:
            self._record_schedule_event(connection, request)
            existing = connection.execute(
                "SELECT * FROM dispatch_outbox WHERE idempotency_key=?", (key,)
            ).fetchone()
            if existing is not None:
                if existing["payload_hash"] != payload_hash:
                    raise ExecutionConflictError(
                        "a dispatch intent already exists for this repository, "
                        "task, and attempt with different inputs"
                    )
                return _from_row(existing)
            event_id = uuid4().hex
            connection.execute(
                "INSERT INTO dispatch_outbox("
                "event_id, event_type, idempotency_key, repo_id, task_id, attempt, "
                "immutable_payload, payload_hash, state) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'PENDING')",
                (
                    event_id,
                    EVENT_TYPE_EXECUTION_DISPATCH,
                    key,
                    request.repo_id,
                    request.task_id,
                    request.attempt,
                    payload,
                    payload_hash,
                ),
            )
            row = connection.execute(
                "SELECT * FROM dispatch_outbox WHERE event_id=?", (event_id,)
            ).fetchone()
            assert row is not None
            return _from_row(row)

    @staticmethod
    def _record_schedule_event(connection, request: ExecutionRequest) -> None:
        present = connection.execute("SELECT to_regclass('task_schedule_events') AS t").fetchone()
        if present is None or present["t"] is None:
            return
        existing = connection.execute(
            "SELECT base_sha FROM task_schedule_events "
            "WHERE task_id=? AND attempt=? AND event_type='dispatch'",
            (request.task_id, request.attempt),
        ).fetchone()
        if existing is not None:
            if existing["base_sha"] != request.base_sha:
                raise ExecutionConflictError(
                    "schedule dispatch event already exists for this task and "
                    "attempt with a different base revision"
                )
            return
        schedule_persistence.insert_schedule_event(
            connection.execute, "?", request.task_id, request.attempt,
            "dispatch", None, request.base_sha,
        )


    def reserve_and_bind(
        self,
        claim: DispatchClaim,
        candidates: Sequence[WorkerNodeStatus],
        runtime: str,
        *,
        excluded_nodes: Collection[str] = frozenset(),
    ) -> tuple[StoredAssignment, ExecutionRequest]:
        """Reserve/recover the assignment and freeze the effective request."""
        with self._assignments.shared_transaction() as connection:
            row = self._claimed_row(connection, claim)
            request = execution_request_from_json(json.loads(row["immutable_payload"]))
            _, verified_hash = canonical_request(request)
            if verified_hash != row["payload_hash"]:
                raise ExecutionConflictError(
                    "stored dispatch payload does not match its recorded hash"
                )
            if row["assignment_id"] is not None:
                assignment = self._assignment_row(connection, row["assignment_id"])
                if row["effective_payload"] is not None:
                    effective = execution_request_from_json(
                        json.loads(row["effective_payload"])
                    )
                    return assignment, effective
                effective, effective_payload, effective_hash = self._freeze_effective(
                    connection, request
                )
                cursor = connection.execute(
                    "UPDATE dispatch_outbox SET effective_payload=?, "
                    "effective_payload_hash=?, updated_at=clock_timestamp() "
                    "WHERE event_id=? AND claim_owner=? AND claim_generation=? "
                    "AND state='CLAIMED'",
                    (
                        effective_payload,
                        effective_hash,
                        claim.event.event_id,
                        claim.owner,
                        claim.generation,
                    ),
                )
                if cursor.rowcount != 1:
                    raise StaleDispatchClaimError(
                        f"dispatch claim for event {claim.event.event_id!r} is stale"
                    )
                return assignment, effective
            effective, effective_payload, effective_hash = self._freeze_effective(
                connection, request
            )
            eligible = [c for c in candidates if c.node_id not in excluded_nodes]
            assignment = self._assignments.reserve_or_get_on(
                connection, request, eligible, runtime
            )
            cursor = connection.execute(
                "UPDATE dispatch_outbox SET assignment_id=?, node_id=?, base_url=?, "
                "service_id=?, effective_payload=?, effective_payload_hash=?, "
                "updated_at=clock_timestamp() "
                "WHERE event_id=? AND claim_owner=? AND claim_generation=? "
                "AND state='CLAIMED'",
                (
                    assignment.execution_id,
                    assignment.node_id,
                    assignment.base_url,
                    assignment.service_id,
                    effective_payload,
                    effective_hash,
                    claim.event.event_id,
                    claim.owner,
                    claim.generation,
                ),
            )
            if cursor.rowcount != 1:
                raise StaleDispatchClaimError(
                    f"dispatch claim for event {claim.event.event_id!r} is stale"
                )
            return assignment, effective

    def _freeze_effective(
        self, connection, request: ExecutionRequest
    ) -> tuple[ExecutionRequest, str, str]:
        authorized, previous_sha = self._assignments.retry_context_on(
            connection, request.repo_id, request.task_id, request.attempt
        )
        effective = request
        if authorized and previous_sha is not None:
            effective = replace(request, base_sha=previous_sha)
        payload, payload_hash = canonical_request(effective)
        return effective, payload, payload_hash

    def get_event(self, event_id: str) -> StoredDispatchEvent | None:
        connection = self._assignments.raw_connection()
        with self._assignments.lock:
            row = connection.execute(
                "SELECT * FROM dispatch_outbox WHERE event_id=%s", (event_id,)
            ).fetchone()
        return _from_row(row) if row is not None else None

    def event_for_request(self, request: ExecutionRequest) -> StoredDispatchEvent | None:
        key = dispatch_idempotency_key(request.repo_id, request.task_id, request.attempt)
        connection = self._assignments.raw_connection()
        with self._assignments.lock:
            row = connection.execute(
                "SELECT * FROM dispatch_outbox WHERE idempotency_key=%s", (key,)
            ).fetchone()
        return _from_row(row) if row is not None else None

    def recovery_hints(
        self, repo_id: str, attempts: dict[str, int]
    ) -> tuple[set[str], float]:
        """Bound work owns slots; try it first, after this snapshot's leases expire."""
        if not attempts or not self._assignments.admission_enabled:
            return set(), 0.0
        with self._assignments.lock:
            rows = self._assignments.raw_connection().execute(
                """
                SELECT p.task_id, d.assignment_id,
                       GREATEST(0, EXTRACT(EPOCH FROM (
                           GREATEST(a.lease_expires_at,
                               CASE WHEN d.state='CLAIMED' THEN d.claim_expires_at END)
                           - clock_timestamp()
                       ))) AS wait_s
                FROM unnest(%s::text[], %s::integer[]) AS p(task_id, attempt)
                LEFT JOIN dispatch_outbox d ON d.repo_id=%s
                    AND d.task_id=p.task_id AND d.attempt=p.attempt
                LEFT JOIN task_attempts a ON a.task_id=p.task_id
                    AND a.attempt=p.attempt AND a.state='leased'
                """,
                (list(attempts), list(attempts.values()), repo_id),
            ).fetchall()
        bound = {row["task_id"] for row in rows if row["assignment_id"] is not None}
        return bound, max(float(row["wait_s"]) for row in rows)

    def completion_outcome(self, task_id: str, attempt: int) -> str | None:
        connection = self._assignments.raw_connection()
        with self._assignments.lock:
            present = connection.execute(
                "SELECT to_regclass('task_schedule_events') AS t"
            ).fetchone()
            if present is None or present["t"] is None:
                return None
            row = connection.execute(
                "SELECT outcome FROM task_schedule_events WHERE task_id=%s "
                "AND attempt=%s AND event_type='completion'",
                (task_id, attempt),
            ).fetchone()
        return row["outcome"] if row is not None else None

    def _assignment_row(self, connection, execution_id: str) -> StoredAssignment:
        row = connection.execute(
            "SELECT * FROM distributed_assignments WHERE execution_id=?",
            (execution_id,),
        ).fetchone()
        if row is None:
            raise RuntimeError(f"assignment {execution_id!r} not found for bound event")
        return self._assignments.from_row(row)

