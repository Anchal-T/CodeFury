"""Internal host contract shared by the SQLite execution-store operations."""

from __future__ import annotations

import sqlite3
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Protocol

from orchestrator.execution.execution_store_models import StoredExecution
from orchestrator.execution.executor import ExecutionResult


class ExecutionStoreHost(Protocol):
    """Infrastructure methods and state supplied by the store facade."""

    _lock: Any

    def _conn(self) -> sqlite3.Connection: ...

    def _transaction(self) -> AbstractContextManager[sqlite3.Connection]: ...

    def _execution(self, row: sqlite3.Row) -> StoredExecution: ...

    def _update(
        self, sql: str, params: tuple[Any, ...], *, require_row: bool = False
    ) -> None: ...

    def _transition(self, execution_id: str, old: str, new: str) -> None: ...

    def _utc_now(self) -> str: ...

    def complete(
        self,
        execution_id: str,
        result: ExecutionResult,
        artifact_path: Path | None,
    ) -> None: ...

    def clear_container(self, execution_id: str) -> None: ...

    def set_runtime_kind(self, execution_id: str, kind: str) -> None: ...
