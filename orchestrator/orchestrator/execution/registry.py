"""Process-local execution registry and workspace reservations."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from threading import Event, Lock
from uuid import uuid4

from orchestrator import telemetry
from orchestrator.execution.execution_store import ExecutionStore
from orchestrator.execution.executor import (
    ExecutionConflictError,
    ExecutionHandle,
    ExecutionNotFoundError,
    ExecutionOutcomeUnknownError,
    ExecutionRequest,
    ExecutionResult,
    ExecutionState,
)
from orchestrator.execution.worktree_manager import WorktreeManager

_START_TRANSITION_ATTEMPTS = 3
_START_TRANSITION_BACKOFF_S = 0.01


@dataclass
class _ExecutionRecord:
    request: ExecutionRequest
    handle: ExecutionHandle
    state: ExecutionState = "queued"
    allow_reuse: bool = False
    future: Future[ExecutionResult] | None = None
    result: ExecutionResult | None = None
    outcome_unknown: str | None = None
    start_recovery_pending: bool = False
    cancel_finalization_event: Event | None = None


class ExecutionRegistry:
    """Track idempotency, state, and branch ownership for one executor."""

    def __init__(
        self,
        *,
        repo_id: str,
        worktrees: WorktreeManager,
        run: Callable[[ExecutionRequest, ExecutionHandle, bool], ExecutionResult],
        max_workers: int,
        store: ExecutionStore | None = None,
        finalize: Callable[[ExecutionRequest, ExecutionResult], ExecutionResult]
        | None = None,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        self.repo_id = repo_id
        self._worktrees = worktrees
        self._run = run
        self._store = store
        self._finalize = finalize
        self._repo_key = os.path.normcase(str(worktrees.repo_root.resolve()))
        self._lock = Lock()
        self._pool = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="local-executor"
        )
        telemetry.capacity(max_workers)
        self._closed = False
        self._records: dict[tuple[str, str, int], _ExecutionRecord] = {}
        self._by_id: dict[str, _ExecutionRecord] = {}
        self._workspace_owners: dict[tuple[str, str, str], str] = {}
        self._active_workspaces: dict[tuple[str, str, str], tuple[str, str, int]] = {}
        self._authorized_retries: dict[tuple[str, str], int] = {}
        if store is not None:
            self._restore_durable_state()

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
            if self._store is not None:
                return self._submit_durable(request, workspace_exists, workspace_key)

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
                record.future = telemetry.submit(self._pool, self._run_record, record)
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
            record = self._record_for(handle)
            self._retry_confirmed_queued_start(record)
            self._raise_if_outcome_unknown(record)
            return record.state

    def active_count(self) -> int:
        """Return accepted executions that have not reached a terminal state."""
        with self._lock:
            return sum(
                record.state in {"queued", "running"} for record in self._by_id.values()
            )

    def request(self, handle: ExecutionHandle) -> ExecutionRequest:
        with self._lock:
            return self._record_for(handle).request

    def wait(self, handle: ExecutionHandle) -> ExecutionResult:
        while True:
            with self._lock:
                record = self._record_for(handle)
                self._retry_confirmed_queued_start(record)
                if (
                    not record.start_recovery_pending
                    or record.future is None
                    or record.future.done()
                ):
                    self._raise_if_outcome_unknown(record)
                if record.result is not None:
                    return record.result
                future = record.future
                finalization_event = record.cancel_finalization_event

            if future is None:
                raise RuntimeError(
                    "execution was submitted without a completion future"
                )
            if finalization_event is not None and not finalization_event.is_set():
                finalization_event.wait()
                continue
            try:
                return future.result()
            except CancelledError:
                with self._lock:
                    self._raise_if_outcome_unknown(record)
                    if record.result is not None:
                        return record.result
                    finalization_event = record.cancel_finalization_event
                if finalization_event is None:
                    raise
                finalization_event.wait()

    def cancel(self, handle: ExecutionHandle) -> bool:
        with self._lock:
            record = self._record_for(handle)
            self._raise_if_outcome_unknown(record)
            future = record.future
            if record.state != "queued" or future is None:
                return False
            if self._store is not None:
                try:
                    self._store.mark_running(handle.execution_id)
                except Exception:
                    stored = None
                    with suppress(Exception):
                        stored = self._store.get(handle.execution_id)
                    if stored is not None and stored.state == "running":
                        record.state = "running"
                    raise
                record.state = "running"
            if not future.cancel():
                return False
            if self._store is None:
                record.state = "cancelled"
            record.cancel_finalization_event = Event()
            result = ExecutionResult(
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
        if self._finalize is not None:
            try:
                result = self._finalize(record.request, result)
            except Exception as exc:
                raise self._mark_outcome_unknown(
                    record, "cancellation finalization failed", exc
                ) from exc
        with self._lock:
            record.state = result.state
            record.result = result
            if record.cancel_finalization_event is not None:
                record.cancel_finalization_event.set()
        return True

    def resolve_review(
        self,
        task_id: str,
        attempt: int,
        retry: bool = False,
        *,
        require_existing: bool = False,
    ) -> None:
        """Release a completed attempt and optionally authorize its retry."""
        key = (self.repo_id, task_id, attempt)
        workspace_key = self._workspace_key(task_id)
        with self._lock:
            record = self._records.get(key)
            if record is None:
                if require_existing:
                    raise ExecutionNotFoundError(
                        f"execution for task {task_id!r}, attempt {attempt} not found"
                    )
                return
            if record.state in ("queued", "running"):
                raise RuntimeError(
                    f"execution {record.handle.execution_id} is not complete"
                )
            if self._store is not None:
                self._store.resolve_review(self.repo_id, task_id, attempt, retry)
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

    def _submit_durable(
        self,
        request: ExecutionRequest,
        workspace_exists: bool,
        workspace_key: tuple[str, str, str],
    ) -> ExecutionHandle:
        assert self._store is not None
        handle = ExecutionHandle(execution_id=uuid4().hex)
        stored, allow_reuse = self._store.insert_submission(
            request,
            execution_id=handle.execution_id,
            workspace_key=self._durable_workspace_key(request.task_id),
            workspace_exists=workspace_exists,
        )
        existing_key = (self.repo_id, request.task_id, request.attempt)
        record = self._records.get(existing_key)
        if record is not None:
            return self._same_request_or_raise(record, request)
        if stored.execution_id != handle.execution_id:
            handle = ExecutionHandle(stored.execution_id)
        state = "running" if stored.state == "finalizing" else stored.state
        record = _ExecutionRecord(
            request=stored.request,
            handle=handle,
            state=state,  # type: ignore[arg-type]
            allow_reuse=allow_reuse,
            result=stored.result if state not in {"queued", "running"} else None,
        )
        self._records[existing_key] = record
        self._by_id[handle.execution_id] = record
        self._workspace_owners[workspace_key] = request.task_id
        if stored.state in {"queued", "running", "finalizing"}:
            self._active_workspaces[workspace_key] = existing_key
        if stored.state == "queued":
            record.future = telemetry.submit(self._pool, self._run_record, record)
        return handle

    def _restore_durable_state(self) -> None:
        assert self._store is not None
        for stored in self._store.executions():
            key = (
                stored.request.repo_id,
                stored.request.task_id,
                stored.request.attempt,
            )
            state = "running" if stored.state == "finalizing" else stored.state
            record = _ExecutionRecord(
                request=stored.request,
                handle=ExecutionHandle(stored.execution_id),
                state=state,  # type: ignore[arg-type]
                allow_reuse=stored.allow_reuse,
                result=stored.result if state not in {"queued", "running"} else None,
            )
            self._records[key] = record
            self._by_id[stored.execution_id] = record

        for reservation in self._store.reservations():
            if reservation.repo_id != self.repo_id:
                continue
            workspace_key = self._workspace_key(reservation.task_id)
            self._workspace_owners[workspace_key] = reservation.task_id
            if reservation.active_execution_id is not None:
                record = self._by_id.get(reservation.active_execution_id)
                self._active_workspaces[workspace_key] = (
                    (self.repo_id, reservation.task_id, record.request.attempt)
                    if record is not None
                    else (self.repo_id, reservation.task_id, 0)
                )
            if reservation.authorized_attempt is not None:
                self._authorized_retries[(self.repo_id, reservation.task_id)] = (
                    reservation.authorized_attempt
                )

        for record in self._records.values():
            if record.state == "queued":
                record.future = telemetry.submit(self._pool, self._run_record, record)

    def _durable_workspace_key(self, task_id: str) -> str:
        _repo, branch, path = self._workspace_key(task_id)
        return f"{branch}::{path}"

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
            if record.state != "running":
                try:
                    self._persist_running(record)
                except ExecutionOutcomeUnknownError as exc:
                    record.outcome_unknown = str(exc)
                    record.start_recovery_pending = True
                    raise
            record.state = "running"
            record.outcome_unknown = None
            record.start_recovery_pending = False
        try:
            result = self._run(record.request, record.handle, record.allow_reuse)
        except Exception as exc:
            if self._store is not None:
                raise self._mark_outcome_unknown(
                    record, "execution runner failed", exc
                ) from exc
            raise
        if self._finalize is not None:
            try:
                result = self._finalize(record.request, result)
            except Exception as exc:
                raise self._mark_outcome_unknown(
                    record, "execution finalization failed", exc
                ) from exc
        with self._lock:
            record.state = result.state
            record.result = result
        return result

    def _persist_running(self, record: _ExecutionRecord) -> None:
        if self._store is None:
            return
        for attempt in range(_START_TRANSITION_ATTEMPTS):
            try:
                self._store.mark_running(record.handle.execution_id)
                return
            except Exception as transition_error:
                try:
                    stored = self._store.get(record.handle.execution_id)
                except Exception as query_error:
                    raise ExecutionOutcomeUnknownError(
                        record.handle,
                        "could not confirm durable queued-to-running transition for "
                        f"{record.handle.execution_id}: {query_error}",
                        request=record.request,
                    ) from query_error
                if stored is not None and stored.state == "running":
                    return
                if stored is None or stored.state != "queued":
                    durable_state = stored.state if stored is not None else "missing"
                    raise ExecutionOutcomeUnknownError(
                        record.handle,
                        "could not confirm durable queued-to-running transition for "
                        f"{record.handle.execution_id}; durable state is "
                        f"{durable_state!r}",
                        request=record.request,
                    ) from transition_error
                if attempt + 1 == _START_TRANSITION_ATTEMPTS:
                    raise ExecutionOutcomeUnknownError(
                        record.handle,
                        "could not persist running state for "
                        f"{record.handle.execution_id}; durable record remains queued "
                        f"after {_START_TRANSITION_ATTEMPTS} attempts: "
                        f"{transition_error}",
                        request=record.request,
                    ) from transition_error
                time.sleep(_START_TRANSITION_BACKOFF_S * (2**attempt))

    def _retry_confirmed_queued_start(self, record: _ExecutionRecord) -> None:
        if not record.start_recovery_pending:
            return
        future = record.future
        if self._store is None or future is None or not future.done() or self._closed:
            return
        try:
            stored = self._store.get(record.handle.execution_id)
        except Exception as exc:
            raise ExecutionOutcomeUnknownError(
                record.handle,
                "could not verify whether failed start transition for "
                f"{record.handle.execution_id} is still queued: {exc}",
                request=record.request,
            ) from exc
        if stored is None or stored.state != "queued":
            return
        try:
            record.future = telemetry.submit(self._pool, self._run_record, record)
        except RuntimeError as exc:
            raise ExecutionOutcomeUnknownError(
                record.handle,
                "could not reschedule confirmed-queued execution "
                f"{record.handle.execution_id}: {exc}",
                request=record.request,
            ) from exc

    def _mark_outcome_unknown(
        self, record: _ExecutionRecord, context: str, exc: Exception
    ) -> ExecutionOutcomeUnknownError:
        message = (
            f"{context} left execution {record.handle.execution_id} "
            f"with an unknown outcome: {type(exc).__name__}: {exc}"
        )
        with self._lock:
            record.outcome_unknown = message
            if record.cancel_finalization_event is not None:
                record.cancel_finalization_event.set()
        return ExecutionOutcomeUnknownError(
            record.handle, message, request=record.request
        )

    @staticmethod
    def _raise_if_outcome_unknown(record: _ExecutionRecord) -> None:
        if record.outcome_unknown is not None:
            raise ExecutionOutcomeUnknownError(record.handle, record.outcome_unknown)
