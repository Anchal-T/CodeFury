"""Durable SQLite records and exclusive ownership for one Worker Service."""

from __future__ import annotations

import os
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Self
from uuid import uuid4

from orchestrator.execution.execution_store_lifecycle import (
    ExecutionLifecycleOperations,
)
from orchestrator.execution.execution_store_models import (
    StoredExecution,
    execution_from_row,
)
from orchestrator.execution.execution_store_queries import ExecutionQueryOperations
from orchestrator.execution.execution_store_reviews import ExecutionReviewOperations
from orchestrator.execution.execution_store_schema import initialize_schema
from orchestrator.execution.execution_store_submissions import (
    ExecutionSubmissionOperations,
)


class ExecutionStore(
    ExecutionSubmissionOperations,
    ExecutionLifecycleOperations,
    ExecutionReviewOperations,
    ExecutionQueryOperations,
):
    """SQLite source of truth and exclusive owner of one Worker Service DB."""

    def __init__(self, db_path: Path, artifact_root: Path | None = None) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifact_root = (
            artifact_root or self.db_path.with_suffix(".artifacts")
        ).resolve()
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._lock_file = None
        self._connection: sqlite3.Connection | None = None
        self._acquire_process_lock()
        try:
            self._connection = sqlite3.connect(
                str(self.db_path), check_same_thread=False, timeout=30
            )
            self._connection.row_factory = sqlite3.Row
            self._connection.execute("PRAGMA busy_timeout=30000")
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA synchronous=FULL")
            initialize_schema(self._connection)
            self.service_id = self._get_or_create_service_id()
        except Exception:
            self.close()
            raise

    def _acquire_process_lock(self) -> None:
        lock_path = self.db_path.with_suffix(self.db_path.suffix + ".service-lock")
        self._lock_file = lock_path.open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                self._lock_file.seek(0)
                if self._lock_file.read(1) == b"":
                    self._lock_file.seek(0)
                    self._lock_file.write(b"0")
                    self._lock_file.flush()
                self._lock_file.seek(0)
                msvcrt.locking(self._lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, BlockingIOError) as exc:
            self._lock_file.close()
            self._lock_file = None
            raise RuntimeError(
                f"Worker Service database is already in use: {self.db_path}"
            ) from exc

    def _get_or_create_service_id(self) -> str:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT value FROM service_meta WHERE key='service_id'"
            ).fetchone()
            if row:
                return str(row["value"])
            service_id = uuid4().hex
            conn.execute(
                "INSERT INTO service_meta(key, value) VALUES ('service_id', ?)",
                (service_id,),
            )
            return service_id

    def bind_artifacts(self, identity: str | None) -> None:
        """Refuse silent fallback or changing stores under pending publications."""
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT value FROM service_meta WHERE key='shared_artifacts'"
            ).fetchone()
            if row:
                if row["value"] != identity:
                    raise RuntimeError("Worker Service artifact backend mismatch")
            elif identity is not None:
                if conn.execute("SELECT 1 FROM executions LIMIT 1").fetchone():
                    raise RuntimeError("use a fresh execution DB for shared artifacts")
                conn.execute(
                    "INSERT INTO service_meta(key, value) VALUES ('shared_artifacts', ?)",
                    (identity,),
                )

    def bind_repository(self, repo_id: str, repo_root: Path) -> None:
        """Bind this durable store to one repository identity and canonical path.

        A database with prior records but no path binding is ambiguous: older
        releases persisted repo IDs but did not prove which clone owned them.
        Such databases must be migrated explicitly instead of being adopted.
        """
        canonical_root = repo_root.expanduser().resolve(strict=True)
        with self._transaction() as conn:
            rows = {
                str(row["key"]): str(row["value"])
                for row in conn.execute(
                    "SELECT key, value FROM service_meta "
                    "WHERE key IN ('repo_id', 'repo_root')"
                )
            }
            if rows:
                if len(rows) != 2:
                    raise RuntimeError(
                        "Worker Service database has incomplete repository ownership metadata"
                    )
                if rows.get("repo_id") != repo_id:
                    raise RuntimeError("Worker Service database repository ID mismatch")
                if os.path.normcase(rows["repo_root"]) != os.path.normcase(
                    str(canonical_root)
                ):
                    raise RuntimeError(
                        "Worker Service database repository path mismatch"
                    )
                return

            tables = (
                "executions",
                "workspace_reservations",
                "review_decisions",
            )
            has_records = any(
                conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()
                for table in tables
            )
            if has_records:
                raise RuntimeError(
                    "Worker Service database has legacy records without a canonical "
                    "repository path; refusing automatic adoption"
                )
            conn.executemany(
                "INSERT INTO service_meta(key, value) VALUES (?, ?)",
                (("repo_id", repo_id), ("repo_root", str(canonical_root))),
            )

    def mark_running(self, execution_id: str) -> None:
        self._transition(execution_id, "queued", "running")

    def _transition(self, execution_id: str, old: str, new: str) -> None:
        now = self._utc_now()
        self._update(
            "UPDATE executions SET state=?, updated_at=?, "
            "started_at=CASE WHEN ?='running' THEN ? ELSE started_at END "
            "WHERE execution_id=? AND state=?",
            (new, now, new, now, execution_id, old),
            require_row=True,
        )

    def _update(self, sql: str, params: tuple, *, require_row: bool = False) -> None:
        with self._transaction() as conn:
            cursor = conn.execute(sql, params)
            if require_row and cursor.rowcount != 1:
                raise RuntimeError("execution state changed unexpectedly")

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._conn()
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.rollback()
                raise
            else:
                try:
                    conn.commit()
                except BaseException:
                    conn.rollback()
                    raise

    def _conn(self) -> sqlite3.Connection:
        if self._connection is None:
            raise RuntimeError("execution store is closed")
        return self._connection

    def _execution(self, row: sqlite3.Row) -> StoredExecution:
        return execution_from_row(row)

    def _utc_now(self) -> str:
        return datetime.now(UTC).isoformat(timespec="milliseconds")

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None
            if self._lock_file is not None:
                try:
                    if os.name == "nt":
                        import msvcrt

                        self._lock_file.seek(0)
                        msvcrt.locking(self._lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
                self._lock_file.close()
                self._lock_file = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
