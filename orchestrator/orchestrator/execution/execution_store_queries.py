"""Read-only durable execution queries."""

from __future__ import annotations

from orchestrator.execution.execution_store_models import (
    StoredExecution,
    execution_from_row,
)
from orchestrator.execution.execution_store_protocol import ExecutionStoreHost


class ExecutionQueryOperations:
    def executions(self: ExecutionStoreHost) -> list[StoredExecution]:
        with self._lock:
            rows = (
                self._conn()
                .execute("SELECT * FROM executions ORDER BY rowid")
                .fetchall()
            )
        return [execution_from_row(row) for row in rows]

    def get_attempt(
        self: ExecutionStoreHost, repo_id: str, task_id: str, attempt: int
    ) -> StoredExecution | None:
        with self._lock:
            row = self._conn().execute(
                "SELECT * FROM executions WHERE repo_id=? AND task_id=? AND attempt=?",
                (repo_id, task_id, attempt),
            ).fetchone()
        return execution_from_row(row) if row else None

    def get(self: ExecutionStoreHost, execution_id: str) -> StoredExecution | None:
        with self._lock:
            row = (
                self._conn()
                .execute(
                    "SELECT * FROM executions WHERE execution_id=?", (execution_id,)
                )
                .fetchone()
            )
        return execution_from_row(row) if row else None
