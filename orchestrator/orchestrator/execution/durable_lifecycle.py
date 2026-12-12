"""Durable Worker Service result publication and crash reconciliation."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace

from orchestrator import telemetry
from orchestrator.execution.artifacts import ArtifactError, ArtifactStore
from orchestrator.execution.code_checkpoints import CodeCheckpoints
from orchestrator.execution.execution_store import ExecutionStore, StoredExecution
from orchestrator.execution.executor import ExecutionRequest, ExecutionResult
from orchestrator.execution.git_bundle import (
    GitBundleError,
    create_git_bundle,
    verify_execution_bundle,
)
from orchestrator.execution.runtime import RuntimeReconciliation, SharedArtifactRuntime, WorkerRuntime
from orchestrator.execution.s3_artifacts import S3Artifacts
from orchestrator.execution.worktree_manager import WorktreeManager

logger = logging.getLogger(__name__)


class DurableExecutionLifecycle:
    def __init__(
        self,
        *,
        store: ExecutionStore,
        artifacts: ArtifactStore | S3Artifacts,
        runtime: WorkerRuntime,
        worktrees: WorktreeManager,
    ) -> None:
        self.store = store
        self.artifacts = artifacts
        self.runtime = runtime
        self.worktrees = worktrees
        self.checkpoints = (
            CodeCheckpoints(store, artifacts, worktrees)
            if isinstance(artifacts, S3Artifacts) else None
        )

    def recover(
        self, resume: Callable[[ExecutionRequest, str], ExecutionResult] | None = None
    ) -> None:
        records = self.store.executions()
        if isinstance(self.artifacts, S3Artifacts):
            # Never let the generic orphan sweep see a partial view of the
            # executions. If storage is unavailable, abort before reconciliation.
            for record in records:
                if record.state not in {"running", "finalizing"}:
                    continue
                self.store.set_cleanup_pending(record.execution_id, True)
                if record.state == "running":
                    assert resume is not None
                    self.finalize(record.request, resume(record.request, record.execution_id))
                else:
                    self._resume_publication(record)
            records = self.store.executions()
        try:
            reconciliation = self.runtime.reconcile(
                records, service_id=self.store.service_id
            )
        except Exception as exc:
            logger.exception("runtime reconciliation failed; fencing all records")
            reconciliation = RuntimeReconciliation(
                frozenset(),
                {
                    record.execution_id: f"runtime reconciliation failed: {exc}"
                    for record in records
                },
            )
        self._apply_cleanup_results(records, reconciliation)
        for record in records:
            if record.state == "running":
                result = self._interrupted_result(record)
                self.finalize(record.request, result)
            elif record.state == "finalizing":
                self._recover_finalizing(record)

    def finalize(
        self, request: ExecutionRequest, result: ExecutionResult
    ) -> ExecutionResult:
        shared = isinstance(self.artifacts, S3Artifacts)
        if shared:
            self.store.set_cleanup_pending(result.execution_id, True)
        try:
            bundle = self._bundle(request, result)
        except Exception as exc:
            result = replace(
                result,
                state="failed",
                diff_ref=None,
                commit_sha=None,
                error=f"durable result bundle creation failed: {type(exc).__name__}: {exc}",
            )
            bundle = None

        self.store.mark_finalizing(result.execution_id, result)
        with telemetry.span("artifacts.publish", execution_id=result.execution_id):
            path = self.artifacts.publish(result, bundle)
        stored_result, stored_bundle = self.artifacts.read(result.execution_id)
        self._validate_pair(request, result, stored_result, stored_bundle)
        if self.checkpoints:
            self.checkpoints.publish(request, result, stored_bundle)
        self.store.complete(result.execution_id, result, path)
        if shared:
            try:
                assert isinstance(self.runtime, SharedArtifactRuntime)
                self.runtime.cleanup_published(self.store.get(result.execution_id), self.store.service_id)
            except (OSError, RuntimeError):
                logger.exception("Job cleanup deferred until Worker Service restart")
            else:
                self.cleanup_succeeded(result.execution_id)
        return result

    def _resume_publication(self, record: StoredExecution) -> None:
        assert isinstance(self.artifacts, S3Artifacts)
        if record.result is None:
            raise ArtifactError("missing durable result; refusing publication")
        eid = record.execution_id
        if not self.artifacts.published(eid):
            self.artifacts.publish(record.result, self._bundle(record.request, record.result))
        result, bundle = self.artifacts.read(eid)
        self._validate_pair(record.request, record.result, result, bundle)
        if self.checkpoints:
            self.checkpoints.publish(record.request, result, bundle)
        self.store.complete(eid, result, self.artifacts.pointer(eid))

    def _bundle(self, request: ExecutionRequest, result: ExecutionResult) -> bytes | None:
        bundle = None
        if (
            result.commit_sha is not None
            and result.diff_ref is not None
            and result.commit_sha.lower() != request.base_sha.lower()
        ):
            bundle = create_git_bundle(
                self.worktrees.repo_root,
                result.diff_ref,
                request.base_sha,
                result.commit_sha,
            )
            if bundle is None:
                raise ArtifactError("worker commit bundle was unexpectedly empty")
            verify_execution_bundle(
                self.worktrees.repo_root,
                bundle,
                base_sha=request.base_sha,
                expected_sha=result.commit_sha,
            )
        return bundle

    def container_created(
        self, execution_id: str, container_id: str, name: str
    ) -> None:
        self.store.set_container(execution_id, container_id, name)
        if isinstance(self.artifacts, S3Artifacts):
            self.store.set_cleanup_pending(execution_id, True)

    def cleanup_succeeded(self, execution_id: str) -> None:
        self.store.clear_container(execution_id)

    def cleanup_failed(self, execution_id: str) -> None:
        self.store.set_cleanup_pending(execution_id, True)

    def _apply_cleanup_results(
        self, records: list[StoredExecution], reconciliation: RuntimeReconciliation
    ) -> None:
        known_ids = {record.execution_id for record in records}
        orphan_errors = set(reconciliation.cleanup_errors) - known_ids
        if orphan_errors:
            details = "; ".join(
                f"{execution_id}: {reconciliation.cleanup_errors[execution_id]}"
                for execution_id in sorted(orphan_errors)
            )
            logger.warning(
                "could not clean orphan Worker Service containers: %s", details
            )

        for record in records:
            error = reconciliation.cleanup_errors.get(record.execution_id)
            if error is not None:
                self.store.set_cleanup_pending(record.execution_id, True)
            elif record.execution_id in reconciliation.cleaned_execution_ids:
                self.store.clear_container(record.execution_id)
            elif record.state == "running":
                # A host process may have outlived this service process. Runtime
                # absence is not proof unless reconciliation explicitly confirms it.
                self.store.set_cleanup_pending(record.execution_id, True)

    def _recover_finalizing(self, record: StoredExecution) -> None:
        if record.result is not None:
            try:
                stored_result, bundle = self.artifacts.read(record.execution_id)
                self._validate_pair(
                    record.request, record.result, stored_result, bundle
                )
            except (
                ArtifactError,
                GitBundleError,
                OSError,
                ValueError,
                TypeError,
            ) as exc:
                result = replace(
                    record.result,
                    state="failed",
                    diff_ref=None,
                    commit_sha=None,
                    error=(
                        "finalization interrupted with invalid artifacts; "
                        f"result was not promoted: {type(exc).__name__}: {exc}"
                    ),
                )
                path = self.artifacts.publish(result, None, replace_existing=True)
                self.store.complete(record.execution_id, result, path)
                return
            path = record.artifact_path or self.artifacts.root / record.execution_id
            self.store.promote_finalizing(record.execution_id, record.result, path)
            return

        result = self._interrupted_result(
            record, reason="finalizing record has no result"
        )
        self.store.replace_finalizing_result(record.execution_id, result)
        path = self.artifacts.publish(result, None, replace_existing=True)
        self.store.complete(record.execution_id, result, path)

    def _validate_pair(
        self,
        request: ExecutionRequest,
        expected_result: ExecutionResult,
        actual_result: ExecutionResult,
        bundle: bytes | None,
    ) -> None:
        if actual_result != expected_result:
            raise ArtifactError(
                "artifact result does not match the durable execution row"
            )
        commit_sha = actual_result.commit_sha
        has_new_commit = (
            commit_sha is not None and commit_sha.lower() != request.base_sha.lower()
        )
        if has_new_commit:
            if bundle is None:
                raise ArtifactError("artifact set is missing the reviewed Git bundle")
            assert commit_sha is not None
            verify_execution_bundle(
                self.worktrees.repo_root,
                bundle,
                base_sha=request.base_sha,
                expected_sha=commit_sha,
            )
        elif bundle is not None:
            raise ArtifactError("artifact bundle has no matching reviewed commit")

    @staticmethod
    def _interrupted_result(
        record: StoredExecution, *, reason: str | None = None
    ) -> ExecutionResult:
        detail = reason or (
            "Worker Service restarted while execution was running; "
            "the outcome is ambiguous and this attempt was not rerun"
        )
        return ExecutionResult(
            execution_id=record.execution_id,
            state="failed",
            worker_exit_code=None,
            test_exit_code=None,
            worker_timed_out=False,
            test_timed_out=False,
            worker_duration_s=None,
            tests_passed=False,
            blocked_marker=False,
            stdout="",
            stderr="",
            test_output="",
            diff_ref=None,
            commit_sha=None,
            error=f"Infrastructure interruption: {detail}",
        )
