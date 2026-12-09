"""Persistent workspace reservations and immutable Manager decisions."""

from __future__ import annotations

from orchestrator.execution.execution_store_models import StoredReservation
from orchestrator.execution.execution_store_protocol import ExecutionStoreHost


class ExecutionReviewOperations:
    def reservations(self: ExecutionStoreHost) -> list[StoredReservation]:
        with self._lock:
            rows = (
                self._conn().execute("SELECT * FROM workspace_reservations").fetchall()
            )
        return [
            StoredReservation(
                row["repo_id"],
                row["workspace_key"],
                row["task_id"],
                row["active_execution_id"],
                row["authorized_attempt"],
                bool(row["cleanup_pending"]),
            )
            for row in rows
        ]

    def review_decision(
        self: ExecutionStoreHost, repo_id: str, task_id: str, attempt: int
    ) -> bool | None:
        with self._lock:
            row = (
                self._conn()
                .execute(
                    "SELECT retry FROM review_decisions WHERE repo_id=? AND task_id=? AND attempt=?",
                    (repo_id, task_id, attempt),
                )
                .fetchone()
            )
        return bool(row["retry"]) if row else None

    def resolve_review(
        self: ExecutionStoreHost, repo_id: str, task_id: str, attempt: int, retry: bool
    ) -> None:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT state FROM executions WHERE repo_id=? AND task_id=? AND attempt=?",
                (repo_id, task_id, attempt),
            ).fetchone()
            if row is None:
                return
            if row["state"] not in {"succeeded", "failed", "timed_out", "cancelled"}:
                raise RuntimeError("execution is not complete")
            reservation = conn.execute(
                "SELECT * FROM workspace_reservations WHERE repo_id=? AND task_id=?",
                (repo_id, task_id),
            ).fetchone()
            if reservation and reservation["cleanup_pending"]:
                raise RuntimeError("workspace cleanup is still pending")
            previous = conn.execute(
                "SELECT retry FROM review_decisions WHERE repo_id=? AND task_id=? AND attempt=?",
                (repo_id, task_id, attempt),
            ).fetchone()
            if previous:
                if bool(previous["retry"]) != retry:
                    raise RuntimeError(
                        "review decision conflicts with persisted decision"
                    )
                return
            conn.execute(
                "INSERT INTO review_decisions(repo_id, task_id, attempt, retry)"
                " VALUES (?, ?, ?, ?)",
                (repo_id, task_id, attempt, int(retry)),
            )
            if reservation:
                conn.execute(
                    "UPDATE workspace_reservations SET active_execution_id=NULL, "
                    "authorized_attempt=? WHERE repo_id=? AND workspace_key=?",
                    (
                        attempt + 1 if retry else None,
                        repo_id,
                        reservation["workspace_key"],
                    ),
                )
