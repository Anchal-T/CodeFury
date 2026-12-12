"""Controller-owned code/task restart, never a serialized agent conversation."""

from __future__ import annotations

import hashlib
import json
from typing import Protocol, runtime_checkable

from orchestrator.execution.artifacts import ArtifactError
from orchestrator.execution.execution_store import ExecutionStore
from orchestrator.execution.execution_store_models import canonical_request
from orchestrator.execution.executor import (
    ExecutionConflictError,
    ExecutionRequest,
    ExecutionResult,
)
from orchestrator.execution.git_bundle import import_git_bundle
from orchestrator.execution.s3_artifacts import S3Artifacts
from orchestrator.execution.worktree_manager import WorktreeManager


@runtime_checkable
class CheckpointSession(Protocol):
    """Per-execution context kept separate from the immutable request hash."""

    checkpoint_summary: str | None


def _summary(request: ExecutionRequest, result: ExecutionResult) -> str:
    progress = (
        f"{len(result.changed_files)} changed files"
        if result.changed_files is not None
        else "file count unavailable"
    )
    tests = "passed" if result.tests_passed else "did not pass"
    return (
        f"Code/task checkpoint only; no conversation restored. Attempt {request.attempt} "
        f"stopped with BLOCKED.md at {result.commit_sha} ({progress}; tests {tests}). "
        "Inspect the saved work and remove BLOCKED.md only after resolving the blocker."
    )


class CodeCheckpoints:
    """The result manifest owns the bundle. The sidecar binds it to one attempt."""

    def __init__(
        self, store: ExecutionStore, artifacts: S3Artifacts, trees: WorktreeManager
    ) -> None:
        self.store = store
        self.artifacts = artifacts
        self.trees = trees

    def _metadata(
        self, request: ExecutionRequest, result: ExecutionResult, bundle: bytes | None
    ) -> bytes:
        # Derive every field from the controller row. Neither logs nor worker
        # output can inject prompt text, an alternate object key or authority.
        fields = {
            "schema": "codefury/code-task/v1",
            "service_id": self.store.service_id,
            "execution_id": result.execution_id,
            "repo_sha256": hashlib.sha256(request.repo_id.encode()).hexdigest(),
            "request_sha256": canonical_request(request)[1],
            "task_id": request.task_id,
            "attempt": request.attempt,
            "base_sha": request.base_sha,
            "commit_sha": result.commit_sha,
            "bundle": "result.bundle" if bundle else None,
            "bundle_sha256": hashlib.sha256(bundle).hexdigest() if bundle else None,
            "summary": _summary(request, result),
        }
        return json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()

    def publish(
        self, request: ExecutionRequest, result: ExecutionResult, bundle: bytes | None
    ) -> None:
        if not result.blocked_marker or not result.commit_sha:
            return
        metadata = self._metadata(request, result, bundle)
        self.artifacts.publish_checkpoint(result.execution_id, metadata)
        if self.artifacts.checkpoint(result.execution_id) != metadata:
            raise ArtifactError("checkpoint read-back mismatch")

    def _source(
        self, request: ExecutionRequest
    ) -> tuple[ExecutionRequest, ExecutionResult, bytes | None] | None:
        if request.attempt <= 1:
            return None
        key = (request.repo_id, request.task_id, request.attempt - 1)
        source = self.store.get_attempt(*key)
        if source is None or source.result is None:
            return None
        result = source.result
        if not result.blocked_marker or not result.commit_sha:
            return None
        if (
            (source.request.repo_id, source.request.task_id, source.request.attempt)
            != key
            or source.cleanup_pending
            or not self.store.review_decision(*key)
            or source.artifact_path != self.artifacts.pointer(source.execution_id)
            or source.execution_id != result.execution_id
            or result.diff_ref != self.trees.branch_name(request.task_id)
            or result.commit_sha.lower() != request.base_sha.lower()
            or source.request_hash != canonical_request(source.request)[1]
        ):
            raise ExecutionConflictError(
                "checkpoint requires an authorized retry at the exact saved revision"
            )
        try:
            stored, bundle = self.artifacts.read(source.execution_id)
            metadata = self.artifacts.checkpoint(source.execution_id)
        except ArtifactError as exc:
            raise ExecutionConflictError("invalid checkpoint artifacts") from exc
        if stored != result or metadata != self._metadata(
            source.request, result, bundle
        ):
            raise ExecutionConflictError("missing or mismatched code/task checkpoint")
        return source.request, result, bundle

    def preflight(self, request: ExecutionRequest) -> None:
        # Reject an incorrect base before consuming the one-shot reservation.
        # Existing requests still go through the registry's idempotency check.
        if (
            request.attempt > 1
            and self.store.get_attempt(
                request.repo_id, request.task_id, request.attempt
            )
            is None
        ):
            self._source(request)

    def restore(self, request: ExecutionRequest) -> str | None:
        # Recheck after transactional admission, including on queued restart.
        source = self._source(request)
        if source is None:
            return None
        previous, result, bundle = source
        import_git_bundle(
            self.trees.repo_root,
            bundle,
            branch=self.trees.branch_name(request.task_id),
            base_sha=previous.base_sha,
            expected_sha=request.base_sha,
        )
        return _summary(previous, result)
