"""Transactional execution insertion and idempotent submission handling."""

from __future__ import annotations

from orchestrator.execution.execution_store_models import (
    StoredExecution,
    canonical_request,
)
from orchestrator.execution.execution_store_protocol import ExecutionStoreHost
from orchestrator.execution.executor import ExecutionConflictError, ExecutionRequest


class ExecutionSubmissionOperations:
    def insert_submission(
        self: ExecutionStoreHost,
        request: ExecutionRequest,
        *,
        execution_id: str,
        workspace_key: str,
        workspace_exists: bool,
    ) -> tuple[StoredExecution, bool]:
        request_json, request_hash = canonical_request(request)
        with self._transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM executions WHERE repo_id=? AND task_id=? AND attempt=?",
                (request.repo_id, request.task_id, request.attempt),
            ).fetchone()
            if existing:
                if existing["request_hash"] != request_hash:
                    raise ExecutionConflictError(
                        "an execution already exists for this repository, task, and attempt with different inputs"
                    )
                return self._execution(existing), bool(existing["allow_reuse"])

            reservation = conn.execute(
                "SELECT * FROM workspace_reservations WHERE repo_id=? AND workspace_key=?",
                (request.repo_id, workspace_key),
            ).fetchone()
            allow_reuse = False
            if reservation is None:
                if workspace_exists:
                    raise ExecutionConflictError(
                        f"unowned workspace or branch already exists for task {request.task_id!r}"
                    )
                conn.execute(
                    "INSERT INTO workspace_reservations"
                    " (repo_id, workspace_key, task_id, active_execution_id)"
                    " VALUES (?, ?, ?, ?)",
                    (request.repo_id, workspace_key, request.task_id, execution_id),
                )
            else:
                if reservation["task_id"] != request.task_id:
                    raise ExecutionConflictError(
                        f"task {request.task_id!r} collides with workspace owned by "
                        f"{reservation['task_id']!r}"
                    )
                if reservation["cleanup_pending"]:
                    raise ExecutionConflictError(
                        f"workspace for task {request.task_id!r} is reserved pending cleanup"
                    )
                if reservation["active_execution_id"] is not None:
                    raise ExecutionConflictError(
                        f"workspace for task {request.task_id!r} is still under review"
                    )
                if reservation["authorized_attempt"] != request.attempt:
                    raise ExecutionConflictError(
                        f"retry for task {request.task_id!r} was not authorized by review"
                    )
                allow_reuse = True
                conn.execute(
                    "UPDATE workspace_reservations SET active_execution_id=?, "
                    "authorized_attempt=NULL WHERE repo_id=? AND workspace_key=?",
                    (execution_id, request.repo_id, workspace_key),
                )

            conn.execute(
                "INSERT INTO executions"
                " (execution_id, repo_id, task_id, attempt, request_json, request_hash,"
                " state, allow_reuse) VALUES (?, ?, ?, ?, ?, ?, 'queued', ?)",
                (
                    execution_id,
                    request.repo_id,
                    request.task_id,
                    request.attempt,
                    request_json,
                    request_hash,
                    int(allow_reuse),
                ),
            )
            row = conn.execute(
                "SELECT * FROM executions WHERE execution_id=?", (execution_id,)
            ).fetchone()
            return self._execution(row), allow_reuse
