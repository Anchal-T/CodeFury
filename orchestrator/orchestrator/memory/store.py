"""SQLite state store (plan §3.2): one file, WAL mode, no server.

Tables: tasks, reports, token_usage. Each row keeps the queryable
columns as real columns and the full pydantic model as a JSON payload, so
contracts can evolve without schema churn. Graph checkpoints live in the
same file under SqliteSaver's own tables (checkpoints/writes), opened via
``StateStore.open_checkpointer()`` on this store's single connection —
SQLite stays the one source of truth for task state and resumable graph
state alike (plan §9 Phase 5).

Thread-safe: worker pipelines run concurrently in ``asyncio.to_thread``
threads, so every public method serializes on a lock and the connection is
opened with ``check_same_thread=False``.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Callable, TypeVar

from langgraph.checkpoint.sqlite import SqliteSaver

from orchestrator.contracts import Report, Task
from orchestrator.memory import schedule_persistence
from orchestrator.memory.checkpointer import SharedConnectionCheckpointer

T = TypeVar("T")


@dataclass(frozen=True)
class VectorRow:
    """One Tier-3 memory entry; ``embedding`` is an opaque BLOB here —
    encoding/decoding is VectorMemory's business (plan §3.5)."""

    source: str
    ref: str
    title: str
    body: str
    dim: int
    embedding: bytes


def _is_lock_error(exc: sqlite3.OperationalError) -> bool:
    text = str(exc).lower()
    return "database is locked" in text or "database table is locked" in text


def _with_lock_retry(op: Callable[[], T]) -> T:
    """Run one write operation, riding out SQLite writer contention.

    Task saves and checkpoint writes hit the same file from independent
    connections (worker threads vs the LangGraph checkpointer). Under bursty
    contention SQLite can also fail fast instead of honoring busy_timeout
    (snapshot upgrades), so each attempt gets the full timeout window and a
    failed attempt retries with backoff.
    """
    for attempt in range(_LOCK_ATTEMPTS):
        try:
            return op()
        except sqlite3.OperationalError as exc:
            if attempt == _LOCK_ATTEMPTS - 1 or not _is_lock_error(exc):
                raise
            time.sleep(_LOCK_BACKOFF_S[min(attempt, len(_LOCK_BACKOFF_S) - 1)])
    raise AssertionError("unreachable")

#: Brief write contention between task saves and checkpoint writes is normal
#: under WAL; wait instead of failing fast with SQLITE_BUSY.
_BUSY_TIMEOUT_MS = 3000
#: ...and when contention outlasts one busy-timeout window (or SQLite skips
#: the busy handler entirely on snapshot upgrades), retry the whole op.
_LOCK_ATTEMPTS = 4
_LOCK_BACKOFF_S = (0.05, 0.1, 0.2)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id          TEXT PRIMARY KEY,
    parent_id   TEXT,
    level       INTEGER NOT NULL,
    status      TEXT NOT NULL,
    assigned_to TEXT,
    payload     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reports (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id      TEXT NOT NULL,
    agent        TEXT NOT NULL,
    tests_passed INTEGER NOT NULL,
    tokens_used  INTEGER NOT NULL,
    created_at   TEXT NOT NULL DEFAULT (datetime('now')),
    payload      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS token_usage (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    level      INTEGER NOT NULL,
    tokens     INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS vector_entries (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    source     TEXT NOT NULL,
    ref        TEXT NOT NULL,
    title      TEXT NOT NULL DEFAULT '',
    body       TEXT NOT NULL DEFAULT '',
    dim        INTEGER NOT NULL,
    embedding  BLOB NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(source, ref)
);
CREATE TABLE IF NOT EXISTS task_dependencies (
    task_id       TEXT NOT NULL,
    depends_on_id TEXT NOT NULL,
    PRIMARY KEY (task_id, depends_on_id)
);
CREATE INDEX IF NOT EXISTS idx_task_dependencies_depends_on
    ON task_dependencies(depends_on_id);
CREATE TABLE IF NOT EXISTS task_schedule_events (
    task_id    TEXT NOT NULL,
    attempt    INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    outcome    TEXT,
    base_sha   TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (task_id, attempt, event_type)
);
"""

class StateStore:
    """Owns all SQLite persistence for the orchestrator."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: sqlite3.Connection | None = None
        self._lock = threading.Lock()

    def connection(self) -> sqlite3.Connection:
        """Open (lazily) and return the shared connection."""
        if self._conn is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def init_schema(self) -> None:
        """Create all tables, switch to WAL mode, and migrate old databases.

        Pre-Phase-5 databases carry a stub ``checkpoints`` table (thread_id +
        payload) that collides with SqliteSaver's own schema; it is dropped —
        but only in that exact legacy shape, never once the saver owns the
        table. Dependencies recorded only in older tasks' JSON payloads are
        reconciled into ``task_dependencies`` (idempotently; see
        ``_backfill_task_dependencies_locked``).
        """
        with self._lock:
            conn = self.connection()

            def _migrate() -> None:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.executescript(_SCHEMA)
                row = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'checkpoints'"
                ).fetchone()
                if row:
                    columns = {col[1] for col in conn.execute("PRAGMA table_info(checkpoints)")}
                    if "checkpoint_ns" not in columns:
                        conn.execute("DROP TABLE checkpoints")
                        conn.commit()
                self._backfill_task_dependencies_locked()

            _with_lock_retry(_migrate)

    def _backfill_task_dependencies_locked(self) -> None:
        """Reconcile ``task_dependencies`` with every task's JSON payload;
        caller must hold ``self._lock``.

        Runs on every ``init_schema`` as one transaction (one commit below):
        each task's rows are deleted and re-inserted from its payload, so
        legacy payload-only dependencies are backfilled AND stale rows for
        dependencies removed from a payload outside ``save_task`` are
        cleaned up. A fresh database has no tasks, so this is a no-op.
        """
        conn = self.connection()
        rows = conn.execute("SELECT id, payload FROM tasks").fetchall()
        schedule_persistence.reconcile_task_dependencies(
            conn.execute, "?", [(row["id"], row["payload"]) for row in rows]
        )
        conn.commit()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> "StateStore":
        with self._lock:
            self.connection()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # -- tasks -------------------------------------------------------------

    def _save_task_locked(self, task: Task) -> None:
        """Persist one task row and its dependencies; caller holds the lock."""
        conn = self.connection()
        conn.execute(
            "INSERT OR REPLACE INTO tasks (id, parent_id, level, status, assigned_to, payload)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (task.id, task.parent_id, task.level, task.status, task.assigned_to, task.model_dump_json()),
        )
        schedule_persistence.sync_task_dependencies(
            conn.execute, "?", task.id, task.dependencies
        )
        conn.commit()

    def _get_task_locked(self, task_id: str) -> Task | None:
        """Load one task; caller must hold self._lock."""
        row = self.connection().execute(
            "SELECT payload FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        return Task.model_validate_json(row["payload"]) if row else None

    def save_task(self, task: Task) -> None:
        with self._lock:
            _with_lock_retry(lambda: self._save_task_locked(task))

    def get_task(self, task_id: str) -> Task | None:
        with self._lock:
            return self._get_task_locked(task_id)

    def set_task_status(self, task_id: str, status: str) -> None:
        """Read-modify-write the status atomically.

        The whole update shares ONE lock acquisition AND one retry unit:
        splitting it across get_task/save_task would let a concurrent
        whole-object save interleave and silently drop this status change
        (last-writer-wins on the row).
        """
        with self._lock:

            def _update() -> None:
                task = self._get_task_locked(task_id)
                if task is None:
                    raise KeyError(f"unknown task id: {task_id}")
                task.status = status
                self._save_task_locked(task)

            _with_lock_retry(_update)

    def tasks_by_parent(self, parent_id: str) -> list[Task]:
        """Children of a task, in insertion order (rowid)."""
        with self._lock:
            rows = self.connection().execute(
                "SELECT payload FROM tasks WHERE parent_id = ? ORDER BY rowid", (parent_id,)
            ).fetchall()
        return [Task.model_validate_json(row["payload"]) for row in rows]

    def tasks_by_status(self, status: str) -> list[Task]:
        """All tasks with the given status, in insertion order (rowid)."""
        with self._lock:
            rows = self.connection().execute(
                "SELECT payload FROM tasks WHERE status = ? ORDER BY rowid", (status,)
            ).fetchall()
        return [Task.model_validate_json(row["payload"]) for row in rows]

    def task_dependencies(self, task_id: str) -> list[str]:
        """Task ids ``task_id`` depends on, sorted by dependency id."""
        with self._lock:
            return schedule_persistence.fetch_task_dependencies(
                self.connection().execute, "?", task_id
            )

    def dependents_of(self, task_id: str) -> list[str]:
        """Task ids that depend on ``task_id``, sorted by task id."""
        with self._lock:
            return schedule_persistence.fetch_dependents_of(
                self.connection().execute, "?", task_id
            )

    def ready_tasks(self, parent_id: str | None = None) -> list[Task]:
        """Pending tasks whose dependencies are all done, in save order.

        A dependency that is missing (or not yet ``done``) blocks readiness.
        """
        with self._lock:
            payloads = schedule_persistence.fetch_ready_payloads(
                self.connection().execute, "?", parent_id, order_by="t.rowid"
            )
        return [Task.model_validate_json(payload) for payload in payloads]

    # -- schedule events (durable dispatch/completion dedupe) ----------------

    def _record_schedule_event(
        self, task_id: str, attempt: int, event_type: str,
        outcome: str | None, base_sha: str | None,
    ) -> bool:
        """Insert one schedule event iff absent; return True iff inserted."""
        inserted = False
        with self._lock:

            def _insert() -> None:
                nonlocal inserted
                # Accumulate BEFORE commit: if this INSERT landed but the
                # commit hits lock contention, the retry's DO NOTHING insert
                # reports rowcount 0 and must not flip True back to False.
                inserted = schedule_persistence.insert_schedule_event(
                    self.connection().execute, "?", task_id, attempt,
                    event_type, outcome, base_sha,
                ) or inserted
                self.connection().commit()

            _with_lock_retry(_insert)
        return inserted

    def record_dispatch_attempt(self, task_id: str, attempt: int, base_sha: str) -> bool:
        """Record the dispatch of ``attempt`` once; False if already recorded."""
        return self._record_schedule_event(task_id, attempt, "dispatch", None, base_sha)

    def record_completion_event(self, task_id: str, attempt: int, outcome: str) -> bool:
        """Record the completion of ``attempt`` once; False if already recorded."""
        return self._record_schedule_event(task_id, attempt, "completion", outcome, None)

    def schedule_events_for_tasks(
        self, task_ids: Sequence[str]
    ) -> list[dict[str, Any]]:
        """Recorded schedule events for ``task_ids``, ordered by
        (task_id, attempt, event_type)."""
        with self._lock:
            return schedule_persistence.fetch_schedule_events(
                self.connection().execute, "?", task_ids
            )

    # -- reports -----------------------------------------------------------

    def save_report(self, report: Report) -> None:
        with self._lock:

            def _insert() -> None:
                self.connection().execute(
                    "INSERT INTO reports (task_id, agent, tests_passed, tokens_used, payload)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (
                        report.task_id,
                        report.agent,
                        int(report.tests_passed),
                        report.tokens_used,
                        report.model_dump_json(),
                    ),
                )
                self.connection().commit()

            _with_lock_retry(_insert)

    def count_reports(self, task_id: str) -> int:
        """Number of reports persisted for ``task_id`` (all attempts)."""
        with self._lock:
            return schedule_persistence.fetch_report_count(
                self.connection().execute, "?", task_id
            )

    def latest_report(self, task_id: str) -> Report | None:
        with self._lock:
            row = self.connection().execute(
                "SELECT payload FROM reports WHERE task_id = ? ORDER BY id DESC LIMIT 1",
                (task_id,),
            ).fetchone()
        return Report.model_validate_json(row["payload"]) if row else None

    def latest_reports(self) -> list[Report]:
        """Latest report per task id — reindex seeds Tier-3 from these."""
        with self._lock:
            rows = self.connection().execute(
                "SELECT payload FROM reports ORDER BY id"
            ).fetchall()
        latest: dict[str, Report] = {}
        for row in rows:
            report = Report.model_validate_json(row["payload"])
            latest[report.task_id] = report
        return list(latest.values())

    # -- token usage ---------------------------------------------------------

    def add_token_usage(self, level: int, tokens: int) -> None:
        """Attribute ``tokens`` to a hierarchy level's own spend (plan §3.6)."""
        with self._lock:

            def _insert() -> None:
                self.connection().execute(
                    "INSERT INTO token_usage (level, tokens) VALUES (?, ?)",
                    (level, tokens),
                )
                self.connection().commit()

            _with_lock_retry(_insert)

    def total_tokens_by_level(self, level: int) -> int:
        with self._lock:
            row = self.connection().execute(
                "SELECT COALESCE(SUM(tokens), 0) AS total FROM token_usage WHERE level = ?",
                (level,),
            ).fetchone()
        return int(row["total"])

    # -- introspection for the CLI -------------------------------------------

    def all_tasks(self) -> list[Task]:
        """Every persisted task, in insertion order (rowid)."""
        with self._lock:
            rows = self.connection().execute(
                "SELECT payload FROM tasks ORDER BY rowid"
            ).fetchall()
        return [Task.model_validate_json(row["payload"]) for row in rows]

    def latest_tokens_by_task(self) -> dict[str, int]:
        """Latest report's tokens_used per task id — display data for `status`."""
        with self._lock:
            rows = self.connection().execute(
                "SELECT task_id, tokens_used FROM reports ORDER BY id"
            ).fetchall()
        tokens: dict[str, int] = {}
        for row in rows:
            tokens[row["task_id"]] = int(row["tokens_used"])
        return tokens

    # -- vector entries (Tier-3 semantic memory) ------------------------------

    def upsert_vector_entry(
        self, *, source: str, ref: str, title: str, body: str,
        dim: int, embedding: bytes,
    ) -> None:
        """Idempotent by (source, ref): resumes and retries replace, never
        duplicate (plan §3.5)."""
        with self._lock:

            def _upsert() -> None:
                self.connection().execute(
                    "INSERT OR REPLACE INTO vector_entries"
                    " (source, ref, title, body, dim, embedding)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (source, ref, title, body, dim, sqlite3.Binary(embedding)),
                )
                self.connection().commit()

            _with_lock_retry(_upsert)

    def vector_rows(self, dim: int | None = None) -> list[VectorRow]:
        """All entries in insertion order; ``dim`` filters mixed-dim rows out."""
        query = "SELECT source, ref, title, body, dim, embedding FROM vector_entries"
        params: tuple = ()
        if dim is not None:
            query += " WHERE dim = ?"
            params = (dim,)
        with self._lock:
            rows = self.connection().execute(query + " ORDER BY id", params).fetchall()
        return [
            VectorRow(
                source=row["source"], ref=row["ref"], title=row["title"],
                body=row["body"], dim=int(row["dim"]), embedding=bytes(row["embedding"]),
            )
            for row in rows
        ]

    # -- introspection -----------------------------------------------------

    def table_names(self) -> tuple[str, ...]:
        with self._lock:
            rows = self.connection().execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        return tuple(row["name"] for row in rows)

    @asynccontextmanager
    async def open_checkpointer(self) -> AsyncIterator[SharedConnectionCheckpointer]:
        """Yield a checkpointer bound to this store's own SQLite connection.

        langgraph 1.x requires an async checkpointer under ``ainvoke``, but a
        second connection writing the same file contends on SQLite's write
        lock and fails with "database is locked". The yielded adapter runs
        the sync SqliteSaver on THIS store's connection, serialized through
        the same mutex as every other operation — one file, one connection,
        one lock (plan §9 Phase 5). Callers enter the context inside their
        ``asyncio.run`` scope; typically that is ``run_approved_leads``.
        """
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        yield SharedConnectionCheckpointer(SqliteSaver(self.connection()), self._lock)
