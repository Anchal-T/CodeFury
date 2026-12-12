"""Durable coordinator-side routing across statically configured worker nodes."""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Self

from orchestrator.config_models import (
    WorkerNodeConfig,
    canonical_worker_endpoint_key,
)
from orchestrator.execution.assignment_store import (
    AssignmentStore,
    PendingReviewDelivery,
    StoredAssignment,
)
from orchestrator.execution.dispatch_dispatcher import DispatchDispatcher
from orchestrator.execution.dispatch_outbox import (
    DeliveryOutcome,
    StoredDispatchEvent,
    request_identity_without_prompt,
)
from orchestrator.execution.executor import (
    AdmissionPendingError,
    ExecutionConflictError,
    ExecutionHandle,
    ExecutionNotFoundError,
    ExecutionOutcomeUnknownError,
    ExecutionRequest,
    ExecutionRequestError,
    ExecutionResult,
    ExecutionState,
)
from orchestrator.execution.node_registry import NodeRegistry, WorkerNodeStatus
from orchestrator.execution.postgres_assignment_store import PostgresAssignmentStore
from orchestrator.execution.postgres_dispatch_outbox import PostgresDispatchOutbox
from orchestrator.execution.remote_executor import RemoteExecutor
from orchestrator.execution.review_delivery import ReviewDeliverer, pinned_remote
from orchestrator.execution.scheduler import NoCapacityError
from orchestrator.execution.serialization import execution_request_from_json
from orchestrator.execution.service_auth import resolve_endpoint_token
from orchestrator.execution.worktree_manager import WorktreeManager

logger = logging.getLogger(__name__)

_TERMINAL_STATES = frozenset({"succeeded", "failed", "timed_out", "cancelled"})


class DistributedExecutor:
    """Route each coordinator execution through one durable node assignment.

    Assignments are reserved before submission and remain pinned even when the
    remote outcome is unknown. This adapter deliberately does not implement
    worker failover.
    """

    def __init__(
        self,
        *,
        nodes: Sequence[WorkerNodeConfig],
        worktrees: WorktreeManager,
        repo_id: str,
        runtime: str,
        assignment_db: Path,
        worker_timeout_s: float = 1800.0,
        health_timeout_s: float = 2.0,
        request_timeout_s: float = 10.0,
        poll_interval_s: float = 0.25,
        connection_recovery_deadline_s: float = 60.0,
        max_backoff_s: float = 5.0,
        registry: NodeRegistry | None = None,
        assignment_store: AssignmentStore | None = None,
        owns_assignment_store: bool | None = None,
        remote_executors: Mapping[str, RemoteExecutor] | None = None,
        dispatch_outbox: PostgresDispatchOutbox | None = None,
        dispatcher_id: str | None = None,
        dispatch_claim_lease_s: float = 120.0,
        dispatch_recovery_deadline_s: float = 30.0,
    ) -> None:
        self.nodes = tuple(nodes)
        if not self.nodes:
            raise ValueError("distributed execution requires at least one worker node")
        self._nodes_by_id = {node.node_id: node for node in self.nodes}
        if len(self._nodes_by_id) != len(self.nodes):
            raise ValueError("worker node IDs must be unique")
        endpoint_ids: dict[tuple[str, str, int], str] = {}
        for node in self.nodes:
            endpoint_key = canonical_worker_endpoint_key(node.base_url)
            if endpoint_key in endpoint_ids:
                raise ValueError(
                    f"worker nodes {endpoint_ids[endpoint_key]!r} and "
                    f"{node.node_id!r} share the same endpoint"
                )
            endpoint_ids[endpoint_key] = node.node_id
        self.repo_id = repo_id
        self.runtime = runtime
        self._registry = registry or NodeRegistry(
            self.nodes, timeout_s=health_timeout_s
        )
        self._owns_registry = registry is None
        self._assignments = assignment_store or AssignmentStore(assignment_db)
        self._owns_assignments = (
            assignment_store is None
            if owns_assignment_store is None
            else owns_assignment_store
        )

        if remote_executors is None:
            self._remotes = {
                node.node_id: RemoteExecutor(
                    base_url=node.base_url,
                    worktrees=worktrees,
                    repo_id=repo_id,
                    worker_timeout_s=worker_timeout_s,
                    request_timeout_s=request_timeout_s,
                    poll_interval_s=poll_interval_s,
                    connection_recovery_deadline_s=connection_recovery_deadline_s,
                    max_backoff_s=max_backoff_s,
                    auth_token=resolve_endpoint_token(
                        node.base_url, auth_token_env=node.auth_token_env
                    ),
                    tls_ca_file=node.tls_ca_file,
                )
                for node in self.nodes
            }
            self._owns_remotes = True
        else:
            self._remotes = dict(remote_executors)
            missing = set(self._nodes_by_id) - set(self._remotes)
            if missing:
                raise ValueError(f"missing RemoteExecutor for nodes: {sorted(missing)}")
            self._owns_remotes = False

        if dispatch_recovery_deadline_s <= 0:
            raise ValueError("dispatch_recovery_deadline_s must be positive")
        self._dispatch_recovery_deadline_s = float(dispatch_recovery_deadline_s)
        if isinstance(self._assignments, PostgresAssignmentStore) and (
            dispatch_outbox is None
        ):
            raise ValueError(
                "PostgreSQL assignments require a dispatch outbox; "
                "pass dispatch_outbox (see build_executor)"
            )
        self._reviews = ReviewDeliverer(
            assignments=self._assignments,
            remotes=self._remotes,
            nodes_by_id=self._nodes_by_id,
            registry=self._registry,
        )
        self._outbox = dispatch_outbox
        self._dispatcher: DispatchDispatcher | None = None
        if dispatch_outbox is not None:
            self._dispatcher = DispatchDispatcher(
                outbox=dispatch_outbox,
                assignments=self._assignments,
                remotes=self._remotes,
                nodes_by_id=self._nodes_by_id,
                runtime=runtime,
                registry=self._registry,
                identity_verifier=self._dispatcher_identity_error,
                repo_id=self.repo_id,
                dispatcher_id=dispatcher_id,
                claim_lease_s=dispatch_claim_lease_s,
            )

    def __enter__(self) -> Self:
        if self._dispatcher is not None:
            try:
                self.reconcile_dispatch_outbox()
            except Exception as exc:
                logger.warning("startup dispatch reconciliation failed: %s", exc)
        return self

    def __exit__(self, *_: object) -> None:
        self.shutdown()

    def submit(self, request: ExecutionRequest) -> ExecutionHandle:
        try:
            existing = self._assignments.get_existing(request)
        except ExecutionConflictError:
            if self._dispatcher is None:
                raise
            existing = self._assignments.get_for_request(
                request.repo_id, request.task_id, request.attempt
            )
            if existing is None or request_identity_without_prompt(
                request
            ) != request_identity_without_prompt(existing.request):
                raise
            request = existing.request
        if existing is not None:
            prepared_event: StoredDispatchEvent | None = None
            if self._dispatcher is not None:
                request, prepared_event = self._prepare_for_submit(request)
            prior_review = (
                self._assignments.pending_review(
                    request.repo_id, request.task_id, request.attempt - 1
                )
                if request.attempt > 1
                else None
            )
            status_cache, delivery_results = self._sync_pending_reviews_targeted()
            if (
                prior_review is not None
                and not delivery_results.get(_review_key(prior_review), False)
                and existing.remote_execution_id is None
                and existing.node_id == prior_review.node_id
            ):
                raise self._review_delivery_unknown(
                    existing,
                    "prior Manager review is not confirmed at the pinned worker; "
                    "the retry remains reserved without submission",
                )
            if self._dispatcher is not None:
                return self._submit_via_outbox(
                    request,
                    existing=existing,
                    candidates=None,
                    excluded_nodes=frozenset(),
                    event=prepared_event,
                )
            if existing.remote_execution_id is None:
                self._ensure_remote_execution(
                    existing, health_status=status_cache.get(existing.node_id)
                )
            return ExecutionHandle(existing.execution_id)

        candidates = self._registry.probe()
        prepared_fresh: StoredDispatchEvent | None = None
        if self._dispatcher is not None:
            request, prepared_fresh = self._prepare_for_submit(request)
        excluded_nodes: set[str] = set()
        skipped_reviews: set[tuple[str, str, int]] = set()
        if request.attempt > 1:
            prior_review = self._assignments.pending_review(
                request.repo_id, request.task_id, request.attempt - 1
            )
            if prior_review is not None:
                confirmed = self._try_deliver_review(
                    prior_review, self._status_for(candidates, prior_review.node_id)
                )
                skipped_reviews.add(_review_key(prior_review))
                if not confirmed:
                    excluded_nodes.add(prior_review.node_id)

        self._sync_pending_reviews(candidates, skip=skipped_reviews)
        if self._dispatcher is not None:
            return self._submit_via_outbox(
                request,
                existing=None,
                candidates=candidates,
                excluded_nodes=frozenset(excluded_nodes),
                event=prepared_fresh,
            )
        eligible = [node for node in candidates if node.node_id not in excluded_nodes]
        assignment = self._assignments.reserve_or_get(request, eligible, self.runtime)
        if assignment.remote_execution_id is None:
            self._ensure_remote_execution(
                assignment,
                health_status=self._status_for(candidates, assignment.node_id),
            )
        return ExecutionHandle(assignment.execution_id)

    def _submit_via_outbox(
        self,
        request: ExecutionRequest,
        *,
        existing: StoredAssignment | None,
        candidates,
        excluded_nodes: frozenset[str],
        event: StoredDispatchEvent | None = None,
    ) -> ExecutionHandle:
        if self._dispatcher is None or self._outbox is None:
            raise RuntimeError("dispatch outbox is not configured")
        if event is None:
            request, event = self._prepare_for_submit(request)
        outcome = self._dispatcher.deliver_event(
            event.event_id, candidates=candidates, excluded_nodes=excluded_nodes
        )
        deadline = time.monotonic() + self._dispatch_recovery_deadline_s
        backoff_s = 0.25
        # With shared admission, temporary pressure must not become a failed
        # worker report. Keep the original intent, refresh node health and
        # leave the surrounding attempt heartbeat running throughout.
        bounded = (
            outcome.state != "ACKNOWLEDGED"
            and self._assignments.admission_enabled
        )
        while time.monotonic() < deadline and (
            outcome.state == "UNKNOWN"
            or (bounded and outcome.state in {"RETRY_WAIT", "CLAIMED"})
        ):
            time.sleep(min(backoff_s, max(0.0, deadline - time.monotonic())))
            backoff_s = min(backoff_s * 2, 2.0)
            follow_up = self._dispatcher.deliver_event(
                event.event_id, candidates=None if bounded else candidates,
                excluded_nodes=excluded_nodes,
            )
            if bounded or follow_up.state != "CLAIMED":
                outcome = follow_up
            refreshed = self._outbox.get_event(event.event_id)
            if refreshed is not None:
                event = refreshed
        if bounded and outcome.state == "CLAIMED":
            # A competing coordinator may bind the claim during our last wait.
            event = self._outbox.get_event(event.event_id) or event
        if bounded and (
            outcome.state == "RETRY_WAIT"
            or (outcome.state == "CLAIMED" and existing is None
                and event.assignment_id is None and outcome.assignment_id is None)
        ):
            raise AdmissionPendingError(
                None, "dispatch still queued for admission; resume the same attempt",
                request=request,
            )
        assignment = existing
        if outcome.assignment_id is not None:
            assignment = self._assignments.get_by_id(outcome.assignment_id) or existing
        if outcome.state == "ACKNOWLEDGED":
            if assignment is None and event.assignment_id is not None:
                assignment = self._assignments.get_by_id(event.assignment_id)
            if assignment is None and existing is not None:
                assignment = existing
            if assignment is None:
                raise ExecutionOutcomeUnknownError(
                    None, "acknowledged dispatch has no assignment", request=request
                )
            return ExecutionHandle(assignment.execution_id)
        error = self._outcome_error(outcome, assignment=assignment, request=request)
        if error is not None:
            raise error
        raise ExecutionOutcomeUnknownError(
            None, "dispatch outcome is unknown", request=request
        )

    def _outcome_error(
        self,
        outcome: DeliveryOutcome,
        *,
        assignment: StoredAssignment | None,
        request: ExecutionRequest,
    ) -> BaseException | None:
        if outcome.state == "ACKNOWLEDGED":
            return None
        if outcome.state == "RETRY_WAIT" and isinstance(
            outcome.error, NoCapacityError
        ):
            return outcome.error
        if outcome.state == "REJECTED":
            if outcome.error is not None:
                return outcome.error
            return ExecutionRequestError(
                outcome.message or "dispatch intent was definitively rejected"
            )
        message = outcome.message or "dispatch outcome is unknown"
        if outcome.state == "CLAIMED":
            return ExecutionOutcomeUnknownError(
                ExecutionHandle(assignment.execution_id)
                if assignment is not None
                else None,
                message,
                request=request,
            )
        if assignment is not None:
            return self._unknown(assignment, message)
        return ExecutionOutcomeUnknownError(None, message, request=request)

    def _prepare_for_submit(self, request: ExecutionRequest):
        """Prepare Stage A, recovering the stored payload on benign replay.

        A restarted worker rebuilds the prompt from mutable context
        (feedback/knowledge may differ); when every immutable identity
        field matches, the stored request wins so replay never regenerates
        a different prompt. Any other difference stays a conflict.
        """
        if self._outbox is None:
            raise RuntimeError("dispatch outbox is not configured")
        try:
            return request, self._outbox.prepare_intent(request)
        except ExecutionConflictError:
            event = self._outbox.event_for_request(request)
            if event is None:
                raise
            stored = execution_request_from_json(json.loads(event.immutable_payload))
            if request_identity_without_prompt(
                request
            ) != request_identity_without_prompt(stored):
                raise
            return stored, self._outbox.prepare_intent(stored)

    def recovery_hints(self, attempts: dict[str, int]) -> tuple[set[str], float]:
        if self._outbox is None:
            return set(), 0.0
        return self._outbox.recovery_hints(self.repo_id, attempts)

    def reconcile_dispatch_outbox(self, *, limit: int = 10) -> list:
        """Deliver/reconcile all due durable dispatch intents (startup path)."""
        if self._dispatcher is None:
            return []
        outcomes: list = []
        for _ in range(10):
            batch = self._dispatcher.deliver_available(limit=limit)
            outcomes.extend(batch)
            if len(batch) < limit:
                break
        return outcomes

    def _frozen_effective_request(
        self, request: ExecutionRequest
    ) -> tuple[ExecutionRequest, bool, str | None] | None:
        if self._outbox is None:
            return None
        event = self._outbox.event_for_request(request)
        if event is None or not event.effective_payload:
            return None
        effective = execution_request_from_json(json.loads(event.effective_payload))
        if effective.base_sha == request.base_sha:
            return effective, False, None
        return effective, True, effective.base_sha

    def status(self, handle: ExecutionHandle) -> ExecutionState:
        assignment = self._assignment_for(handle)
        if assignment.state in _TERMINAL_STATES:
            if assignment.result is None:
                raise self._unknown(
                    assignment, "terminal assignment has no durable result"
                )
            return assignment.state  # type: ignore[return-value]

        remote, remote_handle = self._ensure_remote_execution(assignment)
        try:
            state = remote.status(remote_handle)
        except Exception as exc:
            raise self._remote_unknown(assignment, "status", exc) from exc

        if state in {"queued", "running"}:
            try:
                self._assignments.set_state(assignment.execution_id, state)
            except Exception as exc:
                raise self._unknown(
                    assignment, f"could not persist remote state {state!r}: {exc}"
                ) from exc
        return state

    def wait(self, handle: ExecutionHandle) -> ExecutionResult:
        assignment = self._assignment_for(handle)
        if assignment.state in _TERMINAL_STATES:
            if assignment.result is None:
                raise self._unknown(
                    assignment, "terminal assignment has no durable result"
                )
            return replace(assignment.result, execution_id=assignment.execution_id)

        remote, remote_handle = self._ensure_remote_execution(assignment)
        remote_request, retry_authorized, previous_sha = self._effective_remote_request(
            assignment.request
        )
        try:
            remote.reattach(
                remote_handle,
                remote_request,
                retry_authorized=retry_authorized,
                previous_sha=previous_sha,
            )
            result = remote.wait(remote_handle)
        except Exception as exc:
            raise self._remote_unknown(assignment, "wait", exc) from exc

        if result.execution_id != remote_handle.execution_id:
            raise self._unknown(
                assignment,
                "Worker Service returned a result for a different remote execution",
            )
        try:
            self._assignments.set_state(assignment.execution_id, result.state, result)
        except Exception as exc:
            raise self._unknown(
                assignment, f"could not durably store the remote result: {exc}"
            ) from exc
        return replace(result, execution_id=assignment.execution_id)

    def cancel(self, handle: ExecutionHandle) -> bool:
        assignment = self._assignment_for(handle)
        if assignment.state in _TERMINAL_STATES:
            return False
        remote, remote_handle = self._ensure_remote_execution(assignment)
        try:
            return remote.cancel(remote_handle)
        except Exception as exc:
            raise self._remote_unknown(assignment, "cancel", exc) from exc

    def resolve_review(self, task_id: str, attempt: int, retry: bool = False) -> None:
        assignment = self._assignments.get_for_request(self.repo_id, task_id, attempt)
        if assignment is None:
            return
        if assignment.state == "unknown":
            raise self._unknown(
                assignment, "cannot review an unknown execution outcome"
            )
        if assignment.state not in _TERMINAL_STATES or assignment.result is None:
            raise RuntimeError("assignment has no durably stored terminal result")

        # The coordinator decision and delivery intent commit together. Worker
        # notification is best-effort and may be retried independently.
        self._assignments.resolve_review(self.repo_id, task_id, attempt, retry)
        try:
            pending = self._assignments.pending_review(self.repo_id, task_id, attempt)
        except Exception as exc:
            logger.warning("Could not load pending review delivery: %s", exc)
            return
        if pending is not None:
            self._try_deliver_review(pending, status=None, probe_if_missing=True)

    def shutdown(self) -> None:
        if self._owns_remotes:
            for remote in self._remotes.values():
                remote.shutdown()
        if self._owns_registry:
            self._registry.close()
        if self._owns_assignments:
            self._assignments.close()

    def _ensure_remote_execution(
        self,
        assignment: StoredAssignment,
        *,
        health_status: WorkerNodeStatus | None = None,
    ) -> tuple[RemoteExecutor, ExecutionHandle]:
        if self._dispatcher is not None and self._outbox is not None:
            ensured = self._ensure_via_outbox(assignment)
            if ensured is not None:
                return ensured
        remote = self._remote_for_assignment(assignment)
        if assignment.remote_execution_id is not None:
            # Let RemoteExecutor's bounded reconnect logic handle transient outages.
            # A health probe here would bypass that recovery path for known handles.
            return remote, ExecutionHandle(assignment.remote_execution_id)

        self._require_same_service(
            assignment, status=health_status, for_submission=True
        )
        remote_request, _, _ = self._effective_remote_request(assignment.request)
        try:
            remote_handle = remote.submit(
                remote_request, expected_service_id=assignment.service_id
            )
        except (ExecutionRequestError, ExecutionConflictError) as exc:
            released = self._assignments.release_unsubmitted(assignment.execution_id)
            if released:
                raise
            raise self._unknown(
                assignment,
                "a definitive rejection followed an earlier possibly accepted submission",
            ) from exc
        except Exception as exc:
            raise self._remote_unknown(assignment, "submission", exc) from exc

        try:
            self._assignments.bind_remote_execution_id(
                assignment.execution_id, remote_handle.execution_id
            )
            self._assignments.set_state(assignment.execution_id, "queued")
        except Exception as exc:
            raise self._unknown(
                assignment, f"could not persist the accepted remote handle: {exc}"
            ) from exc
        return remote, remote_handle

    def _ensure_via_outbox(
        self, assignment: StoredAssignment
    ) -> tuple[RemoteExecutor, ExecutionHandle] | None:
        if self._dispatcher is None or self._outbox is None:
            return None
        event = self._outbox.event_for_request(assignment.request)
        if event is None:
            event = self._outbox.prepare_intent(assignment.request)
        if event.state == "ACKNOWLEDGED" and assignment.remote_execution_id is not None:
            return (
                self._remote_for_assignment(assignment),
                ExecutionHandle(assignment.remote_execution_id),
            )
        if event.state == "REJECTED":
            raise ExecutionRequestError(
                event.last_error or "dispatch intent was definitively rejected"
            )
        outcome = self._dispatcher.deliver_event(event.event_id)
        refreshed = (
            self._assignments.get_by_id(outcome.assignment_id)
            if outcome.assignment_id
            else self._assignments.get_for_request(
                assignment.request.repo_id,
                assignment.request.task_id,
                assignment.request.attempt,
            )
        )
        target = refreshed or assignment
        if outcome.state == "ACKNOWLEDGED":
            if outcome.remote_execution_id is None:
                raise self._unknown(
                    target, "acknowledged dispatch has no remote execution ID"
                )
            return (
                self._remote_for_assignment(target),
                ExecutionHandle(outcome.remote_execution_id),
            )
        error = self._outcome_error(
            outcome, assignment=target, request=target.request
        )
        if error is not None:
            raise error
        raise self._unknown(
            target, outcome.message or "dispatch outcome is unknown"
        )

    def _dispatcher_identity_error(self, assignment: StoredAssignment) -> str | None:
        try:
            status = self._registry.probe_node(assignment.node_id)
        except Exception as exc:
            return f"could not verify assigned Worker Service: {exc}"
        return self._pinned_service_error(assignment, status, for_submission=True)

    def _pinned_service_error(
        self,
        assignment: StoredAssignment,
        status: WorkerNodeStatus,
        *,
        for_submission: bool = False,
    ) -> str | None:
        node = self._nodes_by_id.get(assignment.node_id)
        if node is None or node.base_url.rstrip("/") != assignment.base_url.rstrip("/"):
            return (
                f"assigned worker node {assignment.node_id!r} is no longer "
                "configured at its pinned URL"
            )
        if (
            status.node_id != assignment.node_id
            or status.base_url.rstrip("/") != assignment.base_url.rstrip("/")
            or not status.online
            or status.service_id != assignment.service_id
        ):
            return (
                "assigned Worker Service is unavailable or its service identity "
                "changed; the execution remains pinned and will not be failed over"
            )
        if for_submission and self.runtime not in status.supported_runtimes:
            return (
                f"assigned Worker Service no longer supports runtime {self.runtime!r}"
            )
        return None

    def context_revision(self, request: ExecutionRequest) -> str:
        effective, _, _ = self._effective_remote_request(request)
        return effective.base_sha

    def _effective_remote_request(
        self, request: ExecutionRequest
    ) -> tuple[ExecutionRequest, bool, str | None]:
        frozen = self._frozen_effective_request(request)
        if frozen is not None:
            return frozen
        retry_authorized, previous_sha = self._assignments.retry_context(
            request.repo_id, request.task_id, request.attempt
        )
        if retry_authorized and previous_sha is not None:
            return (
                replace(request, base_sha=previous_sha),
                retry_authorized,
                previous_sha,
            )
        return request, retry_authorized, previous_sha

    def _assignment_for(self, handle: ExecutionHandle) -> StoredAssignment:
        assignment = self._assignments.get_by_id(handle.execution_id)
        if assignment is None:
            raise ExecutionNotFoundError(
                f"distributed assignment {handle.execution_id!r} not found"
            )
        return assignment

    def _remote_for_assignment(self, assignment: StoredAssignment) -> RemoteExecutor:
        remote = pinned_remote(assignment, self._nodes_by_id, self._remotes)
        if remote is None:
            raise self._unknown(
                assignment,
                f"assigned worker node {assignment.node_id!r} is no longer configured at its pinned URL",
            )
        return remote

    def _require_same_service(
        self,
        assignment: StoredAssignment,
        *,
        status: WorkerNodeStatus | None = None,
        for_submission: bool = False,
    ) -> WorkerNodeStatus:
        self._remote_for_assignment(assignment)
        if status is None:
            try:
                status = self._registry.probe_node(assignment.node_id)
            except Exception as exc:
                raise self._unknown(
                    assignment, f"could not verify assigned Worker Service: {exc}"
                ) from exc
        error = self._pinned_service_error(
            assignment, status, for_submission=for_submission
        )
        if error is not None:
            raise self._unknown(assignment, error)
        return status

    def _sync_pending_reviews(
        self,
        statuses: Sequence[WorkerNodeStatus],
        *,
        skip: set[tuple[str, str, int]] | None = None,
    ) -> None:
        skipped = skip or set()
        for review in self._assignments.pending_reviews():
            if _review_key(review) in skipped:
                continue
            self._try_deliver_review(review, self._status_for(statuses, review.node_id))

    def _sync_pending_reviews_targeted(
        self,
    ) -> tuple[dict[str, WorkerNodeStatus | None], dict[tuple[str, str, int], bool]]:
        statuses: dict[str, WorkerNodeStatus | None] = {}
        results: dict[tuple[str, str, int], bool] = {}
        for review in self._assignments.pending_reviews():
            if review.node_id not in statuses:
                try:
                    statuses[review.node_id] = self._registry.probe_node(review.node_id)
                except Exception:
                    statuses[review.node_id] = None
            results[_review_key(review)] = self._try_deliver_review(
                review, statuses[review.node_id]
            )
        return statuses, results

    @staticmethod
    def _status_for(
        statuses: Sequence[WorkerNodeStatus], node_id: str
    ) -> WorkerNodeStatus | None:
        return next((status for status in statuses if status.node_id == node_id), None)

    def _try_deliver_review(
        self,
        review: PendingReviewDelivery,
        status: WorkerNodeStatus | None,
        *,
        probe_if_missing: bool = False,
    ) -> bool:
        return self._reviews.deliver(
            review, status, probe_if_missing=probe_if_missing
        )

    def _review_delivery_unknown(
        self, assignment: StoredAssignment, message: str
    ) -> ExecutionOutcomeUnknownError:
        return ExecutionOutcomeUnknownError(
            ExecutionHandle(assignment.execution_id),
            message,
            request=assignment.request,
        )

    def _remote_unknown(
        self, assignment: StoredAssignment, operation: str, exc: Exception
    ) -> ExecutionOutcomeUnknownError:
        return self._unknown(
            assignment,
            f"Worker Service {operation} failed without a safely known outcome: {exc}",
        )

    def _unknown(
        self, assignment: StoredAssignment, message: str
    ) -> ExecutionOutcomeUnknownError:
        try:
            latest = self._assignments.get_by_id(assignment.execution_id)
            if latest is not None and latest.state not in _TERMINAL_STATES:
                self._assignments.set_state(assignment.execution_id, "unknown")
        except (
            sqlite3.Error,
            RuntimeError,
            LookupError,
            ValueError,
            TypeError,
        ) as exc:
            logger.warning(
                "Could not persist unknown state for assignment %s: %s",
                assignment.execution_id,
                exc,
            )
        return ExecutionOutcomeUnknownError(
            ExecutionHandle(assignment.execution_id),
            message,
            request=assignment.request,
        )


def _review_key(review: PendingReviewDelivery) -> tuple[str, str, int]:
    return review.repo_id, review.task_id, review.attempt
