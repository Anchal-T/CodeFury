"""In-process executor that owns one task's worktree, runner, tests, and commit."""

from __future__ import annotations

import math
import re
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Self

from orchestrator import telemetry
from orchestrator.execution.artifacts import ArtifactStore
from orchestrator.execution.code_checkpoints import CheckpointSession
from orchestrator.execution.durable_lifecycle import DurableExecutionLifecycle
from orchestrator.execution.execution_store import ExecutionStore
from orchestrator.execution.executor import (
    ExecutionHandle,
    ExecutionRequest,
    ExecutionRequestError,
    ExecutionResult,
    ExecutionState,
)
from orchestrator.execution.git_bundle import import_execution_bundle
from orchestrator.execution.process_runtime import ProcessRuntime
from orchestrator.execution.registry import ExecutionRegistry
from orchestrator.execution.runner import Runner, RunnerResult
from orchestrator.execution.runtime import RuntimeResult, SharedArtifactRuntime, WorkerRuntime
from orchestrator.execution.s3_artifacts import S3Artifacts, StorageUnavailable
from orchestrator.execution.staged_result import decode_staged
from orchestrator.execution.tests_runner import TestResult
from orchestrator.execution.worktree_manager import WorktreeManager

_FULL_SHA_RE = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")


class LocalExecutor:
    """Run submitted executions in a bounded thread pool with an in-memory registry."""

    def __init__(
        self,
        *,
        worktrees: WorktreeManager,
        runner: Runner,
        repo_id: str | None = None,
        worker_timeout_s: float | None = None,
        max_workers: int = 3,
        runtime: WorkerRuntime | None = None,
        execution_store: ExecutionStore | None = None,
        shared_artifacts: S3Artifacts | None = None,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        self.worktrees = worktrees
        self.runner = runner
        self.runtime = runtime if runtime is not None else ProcessRuntime()
        self.max_workers = max_workers
        self._repo_root = worktrees.repo_root.resolve()
        self.repo_id = repo_id or str(self._repo_root)
        configured_timeout = getattr(runner, "timeout", 1800.0)
        self.worker_timeout_s = float(
            configured_timeout if worker_timeout_s is None else worker_timeout_s
        )
        if not math.isfinite(self.worker_timeout_s) or self.worker_timeout_s <= 0:
            raise ValueError("worker_timeout_s must be a positive finite number")
        self._durable_lifecycle: DurableExecutionLifecycle | None = None
        self.shared_artifacts = shared_artifacts
        self._shared_runtime: SharedArtifactRuntime | None = None
        if shared_artifacts is not None:
            if not isinstance(self.runtime, SharedArtifactRuntime) or execution_store is None:
                raise ValueError("shared artifacts require a durable shared-artifact runtime")
            self.runtime.configure_artifacts(shared_artifacts)
            self._shared_runtime = self.runtime
        if execution_store is not None:
            if shared_artifacts and shared_artifacts.service_id != execution_store.service_id:
                raise ValueError("S3 namespace must match the durable Worker Service")
            execution_store.bind_repository(self.repo_id, self._repo_root)
            execution_store.bind_artifacts(shared_artifacts.identity if shared_artifacts else None)
            self._durable_lifecycle = DurableExecutionLifecycle(
                store=execution_store,
                artifacts=shared_artifacts or ArtifactStore(execution_store.artifact_root),
                runtime=self.runtime,
                worktrees=worktrees,
            )
            self._durable_lifecycle.recover(self._resume_staged)
        self._registry = ExecutionRegistry(
            repo_id=self.repo_id,
            worktrees=worktrees,
            run=self._execute,
            max_workers=max_workers,
            store=execution_store,
            finalize=(
                self._durable_lifecycle.finalize
                if self._durable_lifecycle is not None
                else None
            ),
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.shutdown()

    def submit(self, request: ExecutionRequest) -> ExecutionHandle:
        request = self._normalize_request(request)
        lifecycle = self._durable_lifecycle
        if lifecycle and lifecycle.checkpoints:
            lifecycle.checkpoints.preflight(request)
        return self._registry.submit(request)

    def status(self, handle: ExecutionHandle) -> ExecutionState:
        return self._registry.status(handle)

    @property
    def active_executions(self) -> int:
        """Number of accepted executions that are queued or running."""
        return self._registry.active_count()

    @property
    def service_id(self) -> str:
        """Return the durable service identity or stable repository ID fallback."""
        if self._durable_lifecycle is not None:
            return self._durable_lifecycle.store.service_id
        return self.repo_id

    def request_for(self, handle: ExecutionHandle) -> ExecutionRequest:
        return self._registry.request(handle)

    def durable_artifacts(
        self, handle: ExecutionHandle
    ) -> tuple[ExecutionResult, bytes | None] | None:
        if self._durable_lifecycle is None:
            return None
        stored = self._durable_lifecycle.store.get(handle.execution_id)
        if stored is None or stored.state not in {
            "succeeded",
            "failed",
            "timed_out",
            "cancelled",
        }:
            raise RuntimeError("execution artifacts are not complete")
        if self.shared_artifacts and stored.artifact_path != self.shared_artifacts.pointer(handle.execution_id):
            raise RuntimeError("unexpected shared artifact pointer")
        pair = self._durable_lifecycle.artifacts.read(handle.execution_id)
        if pair[0] != stored.result:
            raise RuntimeError("artifact result does not match durable row")
        return pair

    def wait(self, handle: ExecutionHandle) -> ExecutionResult:
        return self._registry.wait(handle)

    def cancel(self, handle: ExecutionHandle) -> bool:
        return self._registry.cancel(handle)

    def resolve_review(
        self,
        task_id: str,
        attempt: int,
        retry: bool = False,
        *,
        require_existing: bool = False,
    ) -> None:
        self._registry.resolve_review(
            task_id, attempt, retry, require_existing=require_existing
        )

    def shutdown(self) -> None:
        self._registry.shutdown()

    def _normalize_request(self, request: ExecutionRequest) -> ExecutionRequest:
        if not isinstance(request, ExecutionRequest):
            raise ExecutionRequestError("request must be an ExecutionRequest")
        if not request.repo_id:
            raise ExecutionRequestError("repo_id must be nonempty")
        try:
            request_root = Path(request.repo_id).expanduser().resolve(strict=True)
        except (OSError, RuntimeError):
            request_root = None
        if request.repo_id != self.repo_id and request_root != self._repo_root:
            raise ExecutionRequestError(f"unknown repository ID: {request.repo_id!r}")
        if not request.task_id.strip():
            raise ExecutionRequestError("task_id must be nonempty")
        if (
            isinstance(request.attempt, bool)
            or not isinstance(request.attempt, int)
            or request.attempt < 1
        ):
            raise ExecutionRequestError("attempt must be a positive integer")
        if not _FULL_SHA_RE.fullmatch(request.base_sha):
            raise ExecutionRequestError("base_sha must be a full Git commit ID")
        if not isinstance(request.test_command, tuple) or not request.test_command:
            raise ExecutionRequestError(
                "test_command must be a nonempty tuple of argv strings"
            )
        if (
            any(not isinstance(arg, str) for arg in request.test_command)
            or not request.test_command[0].strip()
        ):
            raise ExecutionRequestError(
                "test_command must begin with a nonempty executable"
            )
        for name, timeout in (
            ("worker_timeout_s", request.worker_timeout_s),
            ("test_timeout_s", request.test_timeout_s),
        ):
            if not math.isfinite(timeout) or timeout <= 0:
                raise ExecutionRequestError(f"{name} must be a positive finite number")
        if not math.isclose(
            request.worker_timeout_s, self.worker_timeout_s, rel_tol=0, abs_tol=1e-9
        ):
            raise ExecutionRequestError(
                "worker_timeout_s differs from the configured local runner"
            )
        resources = request.resources
        if resources is not None:
            for name, value in (
                ("cpu_millicores", resources.cpu_millicores),
                ("memory_bytes", resources.memory_bytes),
            ):
                if value is not None and (
                    isinstance(value, bool) or not isinstance(value, int) or value <= 0
                ):
                    raise ExecutionRequestError(
                        f"{name} must be a positive integer when supplied"
                    )
        return replace(request, repo_id=self.repo_id)

    def _resume_staged(self, request: ExecutionRequest, execution_id: str) -> ExecutionResult:
        assert self.shared_artifacts is not None
        with TemporaryDirectory() as scratch:
            try:
                staged = decode_staged(
                    self.shared_artifacts.staged(execution_id),
                    execution_id, request, Path(scratch),
                )
            except StorageUnavailable:
                raise
            except RuntimeError as exc:
                return self._error_result(request, ExecutionHandle(execution_id), exc)
            return self._execute(request, ExecutionHandle(execution_id), False, staged=staged)

    def _execute(
        self, request: ExecutionRequest, handle: ExecutionHandle, allow_reuse: bool,
        *, staged: RuntimeResult | None = None,
    ) -> ExecutionResult:
        lifecycle = self._durable_lifecycle
        runtime_kind = getattr(self.runtime, "kind", None)
        if lifecycle is not None and runtime_kind in {
            "process",
            "docker",
            "kubernetes",
        }:
            lifecycle.store.set_runtime_kind(handle.execution_id, runtime_kind)
        worktree: Path | None = None
        session: object | None = None
        worker: RunnerResult | None = None
        tests: TestResult | None = None
        diff_ref: str | None = None
        commit_sha: str | None = None
        changed_files: tuple[str, ...] | None = None
        runtime_result: RuntimeResult | None = None
        failure: Exception | None = None
        try:
            if staged is not None:
                # No second dispatch. Only use the existing service-owned worktree.
                worktree = self.worktrees.worktree_path(request.task_id)
                diff_ref = self.worktrees.branch_name(request.task_id)
                runtime_result = staged
            else:
                summary = None
                if allow_reuse and lifecycle and lifecycle.checkpoints:
                    summary = lifecycle.checkpoints.restore(request)
                worktree = self.worktrees.create(
                    request.task_id,
                    request.base_sha,
                    allow_reuse=allow_reuse,
                )
                diff_ref = self.worktrees.branch_name(request.task_id)
                with telemetry.span("worker.prepare", execution_id=handle.execution_id):
                    if lifecycle is None:
                        session = self.runtime.prepare(
                            request, repo_root=self._repo_root, worktree=worktree
                        )
                    else:
                        execution_id = handle.execution_id
                        session = self.runtime.prepare(
                            request,
                            repo_root=self._repo_root,
                            worktree=worktree,
                            execution_id=execution_id,
                            service_id=lifecycle.store.service_id,
                            on_container_created=lambda container_id, name: (
                                lifecycle.container_created(execution_id, container_id, name)
                            ),
                            on_cleanup_failed=lambda: lifecycle.cleanup_failed(execution_id),
                        )
                if summary:
                    if not isinstance(session, CheckpointSession):
                        raise RuntimeError("runtime cannot attach a code/task checkpoint")
                    session.checkpoint_summary = summary
                runtime_result = self.runtime.run(session, request, runner=self.runner)
            worker = runtime_result.worker
            tests = runtime_result.tests
            if runtime_result.bundle_path is not None:
                if runtime_result.transfer_sha is None:
                    raise RuntimeError(
                        "runtime returned a bundle without a transfer SHA"
                    )
                trusted_commit = import_execution_bundle(
                    self._repo_root,
                    runtime_result.bundle_path,
                    base_sha=request.base_sha,
                    expected_transfer_sha=runtime_result.transfer_sha,
                    commit_message=request.commit_message,
                )
                if staged is None or not self.worktrees.staged_commit_present(
                    request.task_id, request.base_sha, trusted_commit
                ):
                    self.worktrees.reset_to_commit(
                        request.task_id, request.base_sha, trusted_commit
                    )
            elif runtime_result.transfer_sha is not None:
                raise RuntimeError("runtime returned a transfer SHA without a bundle")
            if self.shared_artifacts is None:
                self.worktrees.commit(request.task_id, request.commit_message)
            commit_sha = self.worktrees.branch_tip(request.task_id)
            if (
                self.shared_artifacts and runtime_result.transfer_sha is None
                and commit_sha.lower() != request.base_sha.lower()
            ):
                raise RuntimeError("worker branch changed without a staged bundle")
            try:
                changed_files = tuple(
                    self.worktrees.changed_files(request.task_id, request.base_sha)
                )
            except RuntimeError:
                pass
        except StorageUnavailable:
            # Keep the running row and Job fenced for startup recovery.
            raise
        except Exception as exc:
            failure = exc
        finally:
            if session is not None and self._shared_runtime is not None:
                self._shared_runtime.release_staging(session)
            elif session is not None:
                cleanup_succeeded = True
                for teardown in (self.runtime.terminate, self.runtime.cleanup):
                    try:
                        teardown(session)
                    except Exception as exc:
                        if teardown == self.runtime.cleanup:
                            cleanup_succeeded = False
                        failure = (
                            exc
                            if failure is None
                            else RuntimeError(
                                f"{failure}; runtime cleanup failed: {exc}"
                            )
                        )
                if self._durable_lifecycle is not None:
                    if cleanup_succeeded:
                        self._durable_lifecycle.cleanup_succeeded(handle.execution_id)
                    else:
                        self._durable_lifecycle.cleanup_failed(handle.execution_id)

        if failure is not None:
            if self.shared_artifacts:
                # Never promote an unverified local tip after a staging/import failure.
                worktree = diff_ref = commit_sha = changed_files = None
            return self._error_result(
                request,
                handle,
                failure,
                worker=worker,
                tests=tests,
                worktree=worktree,
                diff_ref=diff_ref,
                commit_sha=commit_sha,
                changed_files=changed_files,
                blocked_marker=(
                    runtime_result.blocked_marker
                    if runtime_result is not None
                    else False
                ),
            )
        if worker is None or tests is None:
            return self._error_result(
                request,
                handle,
                RuntimeError("runtime completed without worker and test results"),
                worker=worker,
                tests=tests,
                worktree=worktree,
                diff_ref=diff_ref,
                commit_sha=commit_sha,
                changed_files=changed_files,
                blocked_marker=(
                    runtime_result.blocked_marker
                    if runtime_result is not None
                    else False
                ),
            )

        blocked = (
            runtime_result is not None and runtime_result.blocked_marker
        ) or bool(worktree and (worktree / "BLOCKED.md").is_file())
        if worker.timed_out or tests.timed_out:
            state = "timed_out"
        elif worker.returncode != 0 or not tests.passed or blocked:
            state = "failed"
        else:
            state = "succeeded"
        stdout = worker.stdout
        if worker.tokens_used is not None:
            stdout = f"{stdout.rstrip()}\nTOKENS_USED: {worker.tokens_used}".strip()
        return ExecutionResult(
            execution_id=handle.execution_id,
            state=state,
            worker_exit_code=worker.returncode,
            test_exit_code=tests.returncode,
            worker_timed_out=worker.timed_out,
            test_timed_out=tests.timed_out,
            worker_duration_s=worker.duration_s,
            tests_passed=tests.passed,
            blocked_marker=blocked,
            stdout=stdout,
            stderr=worker.stderr,
            test_output=tests.output,
            diff_ref=diff_ref,
            commit_sha=commit_sha,
            changed_files=changed_files,
        )

    def _error_result(
        self,
        request: ExecutionRequest,
        handle: ExecutionHandle,
        exc: Exception,
        *,
        worker: RunnerResult | None = None,
        tests: TestResult | None = None,
        worktree: Path | None = None,
        diff_ref: str | None = None,
        commit_sha: str | None = None,
        changed_files: tuple[str, ...] | None = None,
        blocked_marker: bool = False,
    ) -> ExecutionResult:
        if worktree is not None:
            if diff_ref is None:
                diff_ref = self.worktrees.branch_name(request.task_id)
            if commit_sha is None:
                try:
                    commit_sha = self.worktrees.branch_tip(request.task_id)
                except RuntimeError:
                    pass
            if changed_files is None:
                try:
                    changed_files = tuple(
                        self.worktrees.changed_files(request.task_id, request.base_sha)
                    )
                except RuntimeError:
                    pass
        return ExecutionResult(
            execution_id=handle.execution_id,
            state="failed",
            worker_exit_code=worker.returncode if worker is not None else None,
            test_exit_code=tests.returncode if tests is not None else None,
            worker_timed_out=worker.timed_out if worker is not None else False,
            test_timed_out=tests.timed_out if tests is not None else False,
            worker_duration_s=worker.duration_s if worker is not None else None,
            tests_passed=tests.passed if tests is not None else False,
            blocked_marker=blocked_marker
            or bool(worktree and (worktree / "BLOCKED.md").is_file()),
            stdout=worker.stdout if worker is not None else "",
            stderr=worker.stderr if worker is not None else "",
            test_output=tests.output if tests is not None else "",
            diff_ref=diff_ref,
            commit_sha=commit_sha,
            changed_files=changed_files,
            error=f"{type(exc).__name__}: {exc}",
        )
