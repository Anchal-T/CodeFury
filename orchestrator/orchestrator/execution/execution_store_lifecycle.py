"""State and Docker-ownership persistence for durable executions."""

from __future__ import annotations

import json
from pathlib import Path

from orchestrator.execution.execution_store_models import TERMINAL_STATES
from orchestrator.execution.execution_store_protocol import ExecutionStoreHost
from orchestrator.execution.executor import ExecutionResult
from orchestrator.execution.serialization import execution_result_to_json


class ExecutionLifecycleOperations:
    def set_runtime_kind(self: ExecutionStoreHost, execution_id: str, kind: str) -> None:
        if kind not in {"process", "docker", "kubernetes"}:
            raise ValueError(f"unsupported runtime kind {kind!r}")
        self._update(
            "UPDATE executions SET runtime_kind=?, updated_at=? WHERE execution_id=?",
            (kind, self._utc_now(), execution_id),
        )

    def mark_running(self: ExecutionStoreHost, execution_id: str) -> None:
        self._transition(execution_id, "queued", "running")

    def mark_finalizing(
        self: ExecutionStoreHost, execution_id: str, result: ExecutionResult
    ) -> None:
        self._update(
            "UPDATE executions SET state='finalizing', result_json=?, updated_at=? "
            "WHERE execution_id=? AND state='running'",
            (
                json.dumps(execution_result_to_json(result), sort_keys=True),
                self._utc_now(),
                execution_id,
            ),
            require_row=True,
        )

    def replace_finalizing_result(
        self: ExecutionStoreHost, execution_id: str, result: ExecutionResult
    ) -> None:
        self._update(
            "UPDATE executions SET result_json=?, updated_at=? "
            "WHERE execution_id=? AND state='finalizing'",
            (
                json.dumps(execution_result_to_json(result), sort_keys=True),
                self._utc_now(),
                execution_id,
            ),
            require_row=True,
        )

    def complete(
        self: ExecutionStoreHost,
        execution_id: str,
        result: ExecutionResult,
        artifact_path: Path | None,
    ) -> None:
        if result.state not in TERMINAL_STATES:
            raise ValueError(f"cannot persist nonterminal result {result.state!r}")
        now = self._utc_now()
        serialized = json.dumps(execution_result_to_json(result), sort_keys=True)
        self._update(
            "UPDATE executions SET state=?, result_json=?, artifact_path=?, "
            "completed_at=?, updated_at=?, "
            "container_id=CASE WHEN cleanup_pending=1 THEN container_id ELSE NULL END, "
            "container_name=CASE WHEN cleanup_pending=1 THEN container_name ELSE NULL END "
            "WHERE execution_id=? AND state='finalizing' AND artifact_path IS NULL "
            "AND (result_json=? OR NOT EXISTS "
            "(SELECT 1 FROM service_meta WHERE key='shared_artifacts'))",
            (
                result.state,
                serialized,
                str(artifact_path) if artifact_path else None,
                now,
                now,
                execution_id,
                serialized,
            ),
            require_row=True,
        )

    def promote_finalizing(
        self: ExecutionStoreHost,
        execution_id: str,
        result: ExecutionResult,
        path: Path,
    ) -> None:
        self.complete(execution_id, result, path)

    def set_container(
        self: ExecutionStoreHost, execution_id: str, container_id: str, name: str
    ) -> None:
        self._update(
            "UPDATE executions SET container_id=?, container_name=?, updated_at=? "
            "WHERE execution_id=?",
            (container_id, name, self._utc_now(), execution_id),
        )

    def clear_container(self: ExecutionStoreHost, execution_id: str) -> None:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT repo_id, task_id FROM executions WHERE execution_id=?",
                (execution_id,),
            ).fetchone()
            if row is None:
                return
            conn.execute(
                "UPDATE executions SET container_id=NULL, container_name=NULL, "
                "cleanup_pending=0, updated_at=? WHERE execution_id=?",
                (self._utc_now(), execution_id),
            )
            conn.execute(
                "UPDATE workspace_reservations SET cleanup_pending=0 "
                "WHERE repo_id=? AND task_id=? AND active_execution_id=?",
                (row["repo_id"], row["task_id"], execution_id),
            )

    def set_cleanup_pending(
        self: ExecutionStoreHost, execution_id: str, pending: bool
    ) -> None:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT repo_id, task_id FROM executions WHERE execution_id=?",
                (execution_id,),
            ).fetchone()
            if row is None:
                return
            conn.execute(
                "UPDATE executions SET cleanup_pending=?, updated_at=? WHERE execution_id=?",
                (int(pending), self._utc_now(), execution_id),
            )
            conn.execute(
                "UPDATE workspace_reservations SET cleanup_pending=? "
                "WHERE repo_id=? AND task_id=? AND active_execution_id=?",
                (int(pending), row["repo_id"], row["task_id"], execution_id),
            )

    def clear_reconciled_containers(
        self: ExecutionStoreHost, execution_ids: list[str]
    ) -> None:
        for execution_id in execution_ids:
            self.clear_container(execution_id)
