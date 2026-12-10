"""Shared Manager-review delivery and pinned-remote resolution.

Both the synchronous executor path and the outbox dispatcher must deliver
a prior attempt's review decision to its pinned Worker Service before a
retry can bind there. This module owns that one delivery policy and the
pinned node/URL/remote check both call sites need.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Protocol

from orchestrator.config_models import WorkerNodeConfig
from orchestrator.execution.assignment_store import (
    AssignmentStore,
    PendingReviewDelivery,
    StoredAssignment,
)
from orchestrator.execution.dispatch_outbox import StoredDispatchEvent
from orchestrator.execution.node_registry import WorkerNodeStatus
from orchestrator.execution.remote_executor import RemoteExecutor

logger = logging.getLogger(__name__)


class NodeRegistryLike(Protocol):
    def probe(self) -> list[WorkerNodeStatus]: ...

    def probe_node(self, node_id: str) -> WorkerNodeStatus: ...


def pinned_remote(
    assignment: StoredAssignment,
    nodes_by_id: Mapping[str, WorkerNodeConfig],
    remotes: Mapping[str, RemoteExecutor],
) -> RemoteExecutor | None:
    """Return the remote for an assignment only at its pinned node URL."""
    node = nodes_by_id.get(assignment.node_id)
    remote = remotes.get(assignment.node_id)
    if node is None or remote is None:
        return None
    if node.base_url.rstrip("/") != assignment.base_url.rstrip("/"):
        return None
    return remote


class ReviewDeliverer:
    """Deliver pending Manager reviews to their pinned Worker Services."""

    def __init__(
        self,
        *,
        assignments: AssignmentStore,
        remotes: Mapping[str, RemoteExecutor],
        nodes_by_id: Mapping[str, WorkerNodeConfig],
        registry: NodeRegistryLike,
    ) -> None:
        self._assignments = assignments
        self._remotes = dict(remotes)
        self._nodes_by_id = dict(nodes_by_id)
        self._registry = registry

    def deliver(
        self,
        review: PendingReviewDelivery,
        status: WorkerNodeStatus | None = None,
        *,
        probe_if_missing: bool = False,
    ) -> bool:
        node = self._nodes_by_id.get(review.node_id)
        remote = self._remotes.get(review.node_id)
        if (
            node is None
            or remote is None
            or node.base_url.rstrip("/") != review.base_url.rstrip("/")
        ):
            return False
        if status is None and probe_if_missing:
            try:
                status = self._registry.probe_node(review.node_id)
            except Exception as exc:
                logger.info(
                    "Review delivery probe failed for %s: %s", review.node_id, exc
                )
                return False
        if (
            status is None
            or status.node_id != review.node_id
            or status.base_url.rstrip("/") != review.base_url.rstrip("/")
            or not status.online
            or status.service_id != review.service_id
        ):
            return False
        try:
            remote.resolve_review(
                review.task_id,
                review.attempt,
                review.retry,
                expected_service_id=review.service_id,
            )
        except Exception as exc:
            logger.info(
                "Review delivery remains pending for %s/%s attempt %d: %s",
                review.repo_id,
                review.task_id,
                review.attempt,
                exc,
            )
            return False
        try:
            self._assignments.mark_review_delivered(
                review.repo_id, review.task_id, review.attempt
            )
        except Exception as exc:
            logger.warning("Could not acknowledge review delivery: %s", exc)
            return False
        return True

    def sync_prior_excluded_node(self, event: StoredDispatchEvent) -> str | None:
        """Deliver the prior attempt's review; return the node to exclude."""
        if event.attempt <= 1:
            return None
        pending = self._assignments.pending_review(
            event.repo_id, event.task_id, event.attempt - 1
        )
        if pending is None:
            return None
        if self.deliver(pending, probe_if_missing=True):
            return None
        return pending.node_id
