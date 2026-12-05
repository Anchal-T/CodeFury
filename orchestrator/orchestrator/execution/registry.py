"""Process-local execution registry and workspace reservations."""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock
from uuid import uuid4

from orchestrator.execution.executor import (
    ExecutionConflictError,
    ExecutionHandle,
    ExecutionNotFoundError,
    ExecutionRequest,
    ExecutionResult,
    ExecutionState,
)
from orchestrator.execution.worktree_manager import WorktreeManager


@dataclass
class _ExecutionRecord:
    request: ExecutionRequest
    handle: ExecutionHandle
    state: ExecutionState = "queued"
    allow_reuse: bool = False
    future: Future[ExecutionResult] | None = None
    result: ExecutionResult | None = None


class ExecutionRegistry:
    """Track idempotency, state, and branch ownership for one executor."""

    def __init__(
        self,
        *,
        repo_id: str,
        worktrees: WorktreeManager,
        run: Callable[[ExecutionRequest, ExecutionHandle, bool], ExecutionResult],
        max_workers: int,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        self.repo_id = repo_id
        self._worktrees = worktrees
        self._run = run
        self._repo_key = os.path.normcase(str(worktrees.repo_root.resolve()))
        self._lock = Lock()
        self._pool = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="local-executor"
        )
        self._closed = False
        self._records: dict[tuple[str, str, int], _ExecutionRecord] = {}
        self._by_id: dict[str, _ExecutionRecord] = {}
        self._workspace_owners: dict[tuple[str, str, str], str] = {}
        self._active_workspaces: dict[tuple[str, str, str], tuple[str, str, int]] = {}
        self._authorized_retries: dict[tuple[str, str], int] = {}

    def submit(self, request: ExecutionRequest) -> ExecutionHandle:
        key = (self.repo_id, request.task_id, request.attempt)
        with self._lock:
            existing = self._records.get(key)
            if existing is not None:
                return self._same_request_or_raise(existing, request)

        try:
            workspace_exists = self._worktrees.workspace_exists(request.task_id)
        except RuntimeError as exc:
            raise ExecutionConflictError(f"cannot inspect workspace: {exc}") from exc

        workspace_key = self._workspace_key(request.task_id)
        with self._lock:
            existing = self._records.get(key)
            if existing is not None:
                return self._same_request_or_raise(existing, request)
            if self._closed:
                raise RuntimeError("LocalExecutor is shut down")

            owner = self._workspace_owners.get(workspace_key)
            allow_reuse = False
            retry_key = (self.repo_id, request.task_id)
            if owner is None:
                if workspace_exists:
                    raise ExecutionConflictError(
                        f"unowned workspace or branch already exists for task {request.task_id!r}"
                    )
                self._workspace_owners[workspace_key] = request.task_id
            else:
                if owner != request.task_id:
                    raise ExecutionConflictError(
                        f"task {request.task_id!r} collides with workspace owned by {owner!r}"
                    )
                active = self._active_workspaces.get(workspace_key)
                if active is not None:
                    raise ExecutionConflictError(
                        f"workspace for task {request.task_id!r} is still under review"
                    )
                if self._authorized_retries.get(retry_key) != request.attempt:
                    raise ExecutionConflictError(
                        f"retry for task {request.task_id!r} was not authorized by review"
                    )
                allow_reuse = True
                del self._authorized_retries[retry_key]

            handle = ExecutionHandle(execution_id=uuid4().hex)
            record = _ExecutionRecord(
                request=request,
                handle=handle,
                allow_reuse=allow_reuse,
            )
            self._records[key] = record
            self._by_id[handle.execution_id] = record
            self._active_workspaces[workspace_key] = key
            try:
                record.future = self._pool.submit(self._run_record, record)
            except RuntimeError:
                del self._records[key]
                del self._by_id[handle.execution_id]
                del self._active_workspaces[workspace_key]
                if allow_reuse:
                    self._authorized_retries[retry_key] = request.attempt
                else:
                    self._workspace_owners.pop(workspace_key, None)
                raise
            return handle

    def status(self, handle: ExecutionHandle) -> ExecutionState:
        with self._lock:
            return self._record_for(handle).state

    def wait(self, handle: ExecutionHandle) -> ExecutionResult:
        with self._lock:
            record = self._record_for(handle)
            if record.result is not None:
                return record.result
            future = record.future
        if future is None:
            raise RuntimeError("execution was submitted without a completion future")
        return future.result()

    def cancel(self, handle: ExecutionHandle) -> bool:
        with self._lock:
            record = self._record_for(handle)
            if (
                record.state != "queued"
                or record.future is None
                or not record.future.cancel()
            ):
                return False
            record.state = "cancelled"
            record.result = ExecutionResult(
                execution_id=handle.execution_id,
                state="cancelled",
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
                error="execution cancelled before launch",
            )
            return True

    def resolve_review(self, task_id: str, attempt: int, retry: bool = False) -> None:
        """Release a completed attempt and optionally authorize its retry."""
        key = (self.repo_id, task_id, attempt)
        workspace_key = self._workspace_key(task_id)
        with self._lock:
            record = self._records.get(key)
            if record is None:
                return
            if record.state in ("queued", "running"):
                raise RuntimeError(
                    f"execution {record.handle.execution_id} is not complete"
                )
            if self._active_workspaces.get(workspace_key) == key:
                del self._active_workspaces[workspace_key]
            if retry:
                self._authorized_retries[(self.repo_id, task_id)] = attempt + 1

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._pool.shutdown(wait=True)

    def _same_request_or_raise(
        self, existing: _ExecutionRecord, request: ExecutionRequest
    ) -> ExecutionHandle:
        if existing.request != request:
            raise ExecutionConflictError(
                "an execution already exists for this repository, task, and attempt with different inputs"
            )
        return existing.handle

    def _workspace_key(self, task_id: str) -> tuple[str, str, str]:
        branch = self._worktrees.branch_name(task_id)
        path = self._worktrees.worktree_path(task_id)
        return (self._repo_key, branch.casefold(), str(path.resolve()).casefold())

    def _record_for(self, handle: ExecutionHandle) -> _ExecutionRecord:
        try:
            return self._by_id[handle.execution_id]
        except KeyError as exc:
            raise ExecutionNotFoundError(
                f"unknown execution ID: {handle.execution_id}"
            ) from exc

    def _run_record(self, record: _ExecutionRecord) -> ExecutionResult:
        with self._lock:
            if record.state == "cancelled" and record.result is not None:
                return record.result
            record.state = "running"
        result = self._run(record.request, record.handle, record.allow_reuse)
        with self._lock:
            record.state = result.state
            record.result = result
        return result
