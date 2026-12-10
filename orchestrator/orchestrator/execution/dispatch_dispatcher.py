"""Claim-fenced dispatcher delivering durable dispatch intents.

Delivery always uses the frozen effective request and the pinned
assignment (node + Worker Service identity) created by Stage B. An
ambiguous transport outcome or a Worker Service 409 moves the event to
UNKNOWN and is reconciled by repeating the idempotent submission against
the same service; it never fails the task or selects another node. Only
a definitive 422 rejection from a never-submitted reservation moves the
event to REJECTED (and releases the reservation).
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from uuid import uuid4

from orchestrator.config_models import WorkerNodeConfig
from orchestrator.execution.assignment_store import (
    AssignmentStore,
    StoredAssignment,
)
from orchestrator.execution.dispatch_outbox import (
    DeliveryOutcome,
    DispatchClaim,
    DispatchOutbox,
    StaleDispatchClaimError,
    StoredDispatchEvent,
)
from orchestrator.execution.execution_store_models import canonical_request
from orchestrator.execution.executor import (
    ExecutionConflictError,
    ExecutionRequest,
    ExecutionRequestError,
)
from orchestrator.execution.node_registry import WorkerNodeStatus
from orchestrator.execution.remote_executor import RemoteExecutor
from orchestrator.execution.review_delivery import (
    NodeRegistryLike,
    ReviewDeliverer,
    pinned_remote,
)
from orchestrator.execution.scheduler import NoCapacityError
from orchestrator.execution.serialization import execution_request_from_json

logger = logging.getLogger(__name__)

IdentityVerifier = Callable[[StoredAssignment], "str | None"]


def _backoff_s(delivery_attempts: int) -> float:
    return float(min(2 ** min(delivery_attempts, 5), 30))


class DispatchDispatcher:
    """Deliver claimed outbox events through pinned RemoteExecutors."""

    def __init__(
        self,
        *,
        outbox: DispatchOutbox,
        assignments: AssignmentStore,
        remotes: Mapping[str, RemoteExecutor],
        nodes_by_id: Mapping[str, WorkerNodeConfig],
        runtime: str,
        registry: NodeRegistryLike,
        identity_verifier: IdentityVerifier,
        dispatcher_id: str | None = None,
        claim_lease_s: float = 120.0,
    ) -> None:
        self._outbox = outbox
        self._assignments = assignments
        self._remotes = dict(remotes)
        self._nodes_by_id = dict(nodes_by_id)
        self._runtime = runtime
        self._registry = registry
        self._reviews = ReviewDeliverer(
            assignments=assignments,
            remotes=self._remotes,
            nodes_by_id=self._nodes_by_id,
            registry=registry,
        )
        self._verify_identity = identity_verifier
        self.dispatcher_id = dispatcher_id or uuid4().hex
        if claim_lease_s <= 0:
            raise ValueError("claim_lease_s must be positive")
        self._claim_lease_s = float(claim_lease_s)

    def deliver_available(
        self,
        *,
        limit: int = 10,
        candidates: Sequence[WorkerNodeStatus] | None = None,
        excluded_nodes: frozenset[str] = frozenset(),
    ) -> list[DeliveryOutcome]:
        claims = self._outbox.claim_available(
            self.dispatcher_id, limit=limit, lease_s=self._claim_lease_s
        )
        outcomes: list[DeliveryOutcome] = []
        for claim in claims:
            outcomes.append(
                self._deliver_claimed(
                    claim, candidates=candidates, excluded_nodes=excluded_nodes
                )
            )
        return outcomes

    def deliver_event(
        self,
        event_id: str,
        *,
        candidates: Sequence[WorkerNodeStatus] | None = None,
        excluded_nodes: frozenset[str] = frozenset(),
    ) -> DeliveryOutcome:
        event = self._outbox.get_event(event_id)
        if event is None:
            return DeliveryOutcome(state="REJECTED", message="dispatch event not found")
        if event.state == "ACKNOWLEDGED":
            return DeliveryOutcome(
                state="ACKNOWLEDGED",
                event=event,
                assignment_id=event.assignment_id,
                remote_execution_id=event.remote_execution_id,
            )
        if event.state == "REJECTED":
            error: BaseException
            if event.error_kind == "conflict":
                error = ExecutionConflictError(event.last_error or "dispatch rejected")
            else:
                error = ExecutionRequestError(event.last_error or "dispatch rejected")
            return DeliveryOutcome(
                state="REJECTED",
                event=event,
                assignment_id=event.assignment_id,
                error=error,
                error_kind=event.error_kind,
                message=event.last_error,
            )
        claim = self._outbox.claim_specific(
            event_id, self.dispatcher_id, lease_s=self._claim_lease_s
        )
        if claim is None:
            return DeliveryOutcome(
                state="CLAIMED", event=event,
                message="dispatch event is claimed by another dispatcher",
            )
        return self._deliver_claimed(
            claim, candidates=candidates, excluded_nodes=excluded_nodes
        )

    def _deliver_claimed(
        self,
        claim: DispatchClaim,
        *,
        candidates: Sequence[WorkerNodeStatus] | None,
        excluded_nodes: frozenset[str],
    ) -> DeliveryOutcome:
        event = claim.event
        stop = threading.Event()
        interval = min(30.0, max(0.05, self._claim_lease_s / 3))

        def renew() -> None:
            while not stop.wait(interval):
                try:
                    if not self._outbox.renew_claim(claim, self._claim_lease_s):
                        return
                except Exception:
                    logger.debug("dispatch claim renewal failed for event %s", event.event_id)

        thread = threading.Thread(target=renew, name="dispatch-claim-renewal", daemon=True)
        thread.start()
        try:
            return self._deliver(claim, candidates, excluded_nodes)
        except NoCapacityError as exc:
            try:
                self._outbox.mark_retry_wait(
                    claim, exc, backoff_s=_backoff_s(event.delivery_attempts)
                )
            except StaleDispatchClaimError:
                logger.warning(
                    "dispatch claim for event %s changed during capacity backoff",
                    event.event_id,
                )
                return DeliveryOutcome(state="CLAIMED", event=event, error=exc)
            return DeliveryOutcome(
                state="RETRY_WAIT", event=event, error=exc, message=str(exc)
            )
        except (ExecutionConflictError, ExecutionRequestError) as exc:
            # Definitive Stage-B/pre-submission errors are not ambiguous
            # outcomes: reject without releasing (nothing was bound).
            try:
                self._outbox.mark_rejected(
                    claim, exc,
                    error_kind="conflict" if isinstance(exc, ExecutionConflictError) else "request",
                )
            except StaleDispatchClaimError:
                return DeliveryOutcome(state="CLAIMED", event=event, error=exc)
            return DeliveryOutcome(
                state="REJECTED", event=event, error=exc,
                error_kind="conflict" if isinstance(exc, ExecutionConflictError) else "request",
                message=str(exc),
            )
        except Exception as exc:  # defensive: a bad event must not stall the batch
            logger.warning(
                "dispatch delivery failed for event %s task %s attempt %d: %s",
                event.event_id, event.task_id, event.attempt, exc,
            )
            try:
                self._outbox.mark_unknown(
                    claim, exc, backoff_s=_backoff_s(event.delivery_attempts)
                )
            except Exception:
                logger.warning("could not mark dispatch event %s UNKNOWN", event.event_id)
            return DeliveryOutcome(state="UNKNOWN", event=event, error=exc, message=str(exc))
        finally:
            stop.set()
            thread.join(timeout=5)

    def _deliver(
        self,
        claim: DispatchClaim,
        candidates: Sequence[WorkerNodeStatus] | None,
        excluded_nodes: frozenset[str],
    ) -> DeliveryOutcome:
        resolved = self._resolve_assignment(claim, candidates, excluded_nodes)
        if isinstance(resolved, DeliveryOutcome):
            return resolved
        assignment, effective = resolved
        if assignment.remote_execution_id is not None:
            return self._acknowledge(claim, assignment, assignment.remote_execution_id)
        identity_error = self._verify_identity(assignment)
        if identity_error is not None:
            return self._unknown(claim, identity_error, assignment)
        remote = pinned_remote(assignment, self._nodes_by_id, self._remotes)
        if remote is None:
            return self._unknown(
                claim,
                f"assigned worker node {assignment.node_id!r} is no longer "
                "configured at its pinned URL",
                assignment,
            )
        return self._submit_and_ack(claim, assignment, effective, remote)

    def _resolve_assignment(
        self,
        claim: DispatchClaim,
        candidates: Sequence[WorkerNodeStatus] | None,
        excluded_nodes: frozenset[str],
    ) -> tuple[StoredAssignment, ExecutionRequest] | DeliveryOutcome:
        event = claim.event
        if event.assignment_id is not None:
            return self._resolve_bound(claim, event)
        completion = self._outbox.completion_outcome(event.task_id, event.attempt)
        if completion in {"merged", "failed", "retry"}:
            self._outbox.mark_rejected(
                claim, "attempt already has a durable completion event",
                error_kind="superseded",
                release_assignment_id=event.assignment_id,
            )
            return DeliveryOutcome(state="REJECTED", event=event, error_kind="superseded")
        excluded = set(excluded_nodes)
        prior_node = self._sync_prior_review(event)
        if prior_node is not None:
            excluded.add(prior_node)
        probe = candidates if candidates is not None else self._registry.probe()
        assignment, effective = self._outbox.reserve_and_bind(
            claim, probe, self._runtime, excluded_nodes=frozenset(excluded)
        )
        return assignment, effective

    def _resolve_bound(
        self, claim: DispatchClaim, event: StoredDispatchEvent
    ) -> tuple[StoredAssignment, ExecutionRequest] | DeliveryOutcome:
        stored = self._assignments.get_by_id(event.assignment_id or "")
        if stored is None:
            return self._unknown(
                claim, "bound assignment no longer exists; outcome retained as unknown"
            )
        assignment = stored
        if assignment.remote_execution_id is not None:
            return self._acknowledge(claim, assignment, assignment.remote_execution_id)
        if event.effective_payload is None:
            assignment, effective = self._outbox.reserve_and_bind(
                claim, [], self._runtime
            )
        else:
            effective = self._verified_effective(event)
        excluded_node = self._sync_prior_review(event)
        if excluded_node is not None and excluded_node == assignment.node_id:
            return self._unknown(
                claim,
                "prior Manager review is not confirmed at the pinned worker; "
                "the retry remains reserved without submission",
                assignment,
            )
        return assignment, effective

    def _verified_effective(self, event: StoredDispatchEvent) -> ExecutionRequest:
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

    def _submit_and_ack(
        self,
        claim: DispatchClaim,
        assignment: StoredAssignment,
        effective: ExecutionRequest,
        remote: RemoteExecutor,
    ) -> DeliveryOutcome:
        event = self._outbox.get_event(claim.event.event_id) or claim.event
        try:
            handle = remote.submit(effective, expected_service_id=assignment.service_id)
        except ExecutionConflictError as exc:
            return self._unknown(
                claim,
                "Worker Service conflict leaves the outcome pinned and unknown: "
                f"{exc}",
                assignment,
            )
        except ExecutionRequestError as exc:
            released = self._outbox.mark_rejected(
                claim, exc, error_kind="request",
                release_assignment_id=assignment.execution_id,
            )
            if not released:
                return self._unknown(
                    claim,
                    "a definitive rejection followed an earlier possibly "
                    "accepted submission",
                    assignment,
                )
            return DeliveryOutcome(
                state="REJECTED", event=event, assignment_id=assignment.execution_id,
                error=exc, error_kind="request", message=str(exc),
            )
        except Exception as exc:
            return self._unknown(
                claim,
                f"Worker Service submission outcome is unknown: {exc}",
                assignment,
            )
        return self._acknowledge(claim, assignment, handle.execution_id)

    def _acknowledge(
        self, claim: DispatchClaim, assignment: StoredAssignment, remote_id: str
    ) -> DeliveryOutcome:
        try:
            acked = self._outbox.acknowledge(claim, remote_id)
        except ExecutionConflictError as exc:
            return self._unknown(claim, str(exc), assignment)
        except StaleDispatchClaimError:
            current = self._outbox.get_event(claim.event.event_id)
            if current is not None and current.state == "ACKNOWLEDGED":
                return DeliveryOutcome(
                    state="ACKNOWLEDGED", event=current,
                    assignment_id=assignment.execution_id,
                    remote_execution_id=current.remote_execution_id,
                )
            return DeliveryOutcome(
                state="CLAIMED", event=claim.event,
                assignment_id=assignment.execution_id,
                message="dispatch claim changed during acknowledgement",
            )
        return DeliveryOutcome(
            state="ACKNOWLEDGED", event=acked,
            assignment_id=assignment.execution_id,
            remote_execution_id=remote_id,
        )

    def _sync_prior_review(self, event: StoredDispatchEvent) -> str | None:
        """Deliver the prior attempt's Manager review; return node to exclude."""
        if event.attempt <= 1:
            return None
        pending = self._assignments.pending_review(
            event.repo_id, event.task_id, event.attempt - 1
        )
        if pending is None:
            return None
        if self._reviews.deliver(pending, probe_if_missing=True):
            return None
        return pending.node_id

    def _unknown(
        self, claim: DispatchClaim, message: str,
        assignment: StoredAssignment | None = None,
    ) -> DeliveryOutcome:
        self._outbox.mark_unknown(
            claim, message, backoff_s=_backoff_s(claim.event.delivery_attempts)
        )
        return DeliveryOutcome(
            state="UNKNOWN", event=claim.event,
            assignment_id=assignment.execution_id if assignment else claim.event.assignment_id,
            message=message,
        )
