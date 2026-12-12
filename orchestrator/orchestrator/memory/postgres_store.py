"""PostgreSQL implementation of the orchestrator state-store API."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, AsyncIterator

from orchestrator.contracts import Report, Task
from orchestrator.memory import schedule_persistence
from orchestrator.memory.postgres_attempts import AttemptLease, PostgresAttemptStore
from orchestrator.memory.postgres_merge_queue import PostgresMergeQueue
from orchestrator.memory.postgres_state_schema import apply_migrations

if TYPE_CHECKING:
    from orchestrator.memory.role_context import RoleContext


@dataclass(frozen=True)
class VectorRow:
    """One semantic-memory entry with an opaque encoded embedding."""

    source: str
    ref: str
    title: str
    body: str
    dim: int
    embedding: bytes


class PostgresStateStore:
    """Persist task and report state in a shared PostgreSQL database."""

    requires_selector_event_loop = True
    role_context: RoleContext | None = None

    def __init__(self, dsn: str) -> None:
        if not isinstance(dsn, str) or not dsn.strip():
            raise ValueError("PostgreSQL DSN must be a nonempty string")
        self.dsn = dsn
        self._connection = None
        self._lock = threading.RLock()
        self._attempts = PostgresAttemptStore(self.connection, self._lock)

    def connection(self):
        """Return the lazily opened, thread-safe psycopg connection."""
        with self._lock:
            if self._connection is None:
                try:
                    import psycopg
                    from psycopg.rows import dict_row
                except ImportError as exc:
                    raise RuntimeError(
                        "PostgresStateStore requires psycopg 3"
                    ) from exc
                self._connection = psycopg.connect(
                    self.dsn, row_factory=dict_row, autocommit=True
                )
            return self._connection

    def init_schema(self) -> None:
        """Apply each PostgreSQL schema migration once, under an advisory lock."""
        connection = self.connection()
        with self._lock:
            apply_migrations(connection)

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def __enter__(self) -> "PostgresStateStore":
        self.connection()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def save_task(self, task: Task) -> None:
        with self._lock:
            connection = self.connection()
            with connection.transaction():
                connection.execute(
                    "INSERT INTO tasks(id,parent_id,level,status,assigned_to,payload) "
                    "VALUES(%s,%s,%s,%s,%s,%s) ON CONFLICT(id) DO UPDATE SET "
                    "insertion_id=nextval(pg_get_serial_sequence('tasks',"
                    "'insertion_id')::regclass), parent_id=EXCLUDED.parent_id, "
                    "level=EXCLUDED.level, status=EXCLUDED.status, "
                    "assigned_to=EXCLUDED.assigned_to, payload=EXCLUDED.payload",
                    (
                        task.id,
                        task.parent_id,
                        task.level,
                        task.status,
                        task.assigned_to,
                        task.model_dump_json(),
                    ),
                )
                schedule_persistence.sync_task_dependencies(
                    connection.execute, "%s", task.id, task.dependencies)

    def get_task(self, task_id: str) -> Task | None:
        with self._lock:
            row = self.connection().execute(
                "SELECT payload FROM tasks WHERE id=%s", (task_id,)
            ).fetchone()
        return Task.model_validate_json(row["payload"]) if row else None

    def set_task_status(self, task_id: str, status: str) -> None:
        connection = self.connection()
        with self._lock, connection.transaction():
            row = connection.execute(
                "SELECT payload FROM tasks WHERE id=%s FOR UPDATE", (task_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown task id: {task_id}")
            task = Task.model_validate_json(row["payload"])
            task.status = status
            connection.execute(
                "UPDATE tasks SET insertion_id=nextval(pg_get_serial_sequence("
                "'tasks','insertion_id')::regclass), status=%s,payload=%s WHERE id=%s",
                (status, task.model_dump_json(), task_id),
            )

    def tasks_by_parent(self, parent_id: str) -> list[Task]:
        with self._lock:
            rows = self.connection().execute(
                "SELECT payload FROM tasks WHERE parent_id=%s ORDER BY insertion_id",
                (parent_id,),
            ).fetchall()
        return [Task.model_validate_json(row["payload"]) for row in rows]

    def tasks_by_status(self, status: str) -> list[Task]:
        with self._lock:
            rows = self.connection().execute(
                "SELECT payload FROM tasks WHERE status=%s ORDER BY insertion_id", (status,)
            ).fetchall()
        return [Task.model_validate_json(row["payload"]) for row in rows]

    def task_dependencies(self, task_id: str) -> list[str]:
        with self._lock:
            return schedule_persistence.fetch_task_dependencies(
                self.connection().execute, "%s", task_id)

    def dependents_of(self, task_id: str) -> list[str]:
        with self._lock:
            return schedule_persistence.fetch_dependents_of(
                self.connection().execute, "%s", task_id)

    def ready_tasks(self, parent_id: str | None = None) -> list[Task]:
        """Ready tasks by descending priority, in save order for ties."""
        with self._lock:
            payloads = schedule_persistence.fetch_ready_payloads(
                self.connection().execute, "%s", parent_id,
                order_by="COALESCE((t.payload::jsonb ->> 'priority')::int, 0) DESC, t.insertion_id",
            )
        return [Task.model_validate_json(payload) for payload in payloads]

    def _record_schedule_event(
        self, task_id: str, attempt: int, event_type: str,
        outcome: str | None, base_sha: str | None,
    ) -> bool:
        """Insert one schedule event iff absent; return True iff inserted."""
        with self._lock:
            connection = self.connection()
            with connection.transaction():
                return schedule_persistence.insert_schedule_event(
                    connection.execute, "%s", task_id, attempt, event_type,
                    outcome, base_sha)

    def record_dispatch_attempt(self, task_id: str, attempt: int, base_sha: str) -> bool:
        """Record the dispatch of ``attempt`` once; False if already recorded."""
        return self._record_schedule_event(task_id, attempt, "dispatch", None, base_sha)

    def record_completion_event(self, task_id: str, attempt: int, outcome: str) -> bool:
        """Record the completion of ``attempt`` once; False if already recorded."""
        return self._record_schedule_event(task_id, attempt, "completion", outcome, None)

    def schedule_events_for_tasks(self, task_ids: Sequence[str]) -> list[dict[str, Any]]:
        """Recorded schedule events for ``task_ids``, ordered by (task_id, attempt, event_type)."""
        with self._lock:
            return schedule_persistence.fetch_schedule_events(
                self.connection().execute, "%s", task_ids)

    def save_report(self, report: Report) -> None:
        with self._lock:
            connection = self.connection()
            with connection.transaction():
                connection.execute(
                    "INSERT INTO reports(task_id,agent,tests_passed,tokens_used,payload) "
                    "VALUES(%s,%s,%s,%s,%s)",
                    (
                        report.task_id,
                        report.agent,
                        report.tests_passed,
                        report.tokens_used,
                        report.model_dump_json(),
                    ),
                )

    def claim_attempt(
        self, task_id: str, attempt: int, owner_id: str, lease_seconds: int = 30
    ) -> AttemptLease | None:
        return self._attempts.claim_attempt(task_id, attempt, owner_id, lease_seconds)

    def heartbeat_attempt(
        self, lease: AttemptLease, lease_seconds: int = 30
    ) -> AttemptLease | None:
        return self._attempts.heartbeat_attempt(lease, lease_seconds)

    def complete_attempt(
        self,
        lease: AttemptLease,
        report: Report,
        task_status: str | None = None,
    ) -> bool:
        return self._attempts.complete_attempt(lease, report, task_status)

    def publication_guard(self, report: Report, attempt: int, *, replay: bool = False):
        return self._attempts.publication_guard(report, attempt, replay=replay)

    def merge_decision(self, task_id: str, attempt: int) -> dict | None:
        """Look up a terminal review without re-running Git or the tests."""
        with self._lock:
            return self.connection().execute(
                "SELECT q.outcome,q.error,q.conflicts FROM merge_queue q "
                "JOIN task_attempts a USING (fencing_token) "
                "WHERE a.task_id=%s AND a.attempt=%s "
                "AND q.outcome IN ('merged','rejected','conflict')",
                (task_id, attempt),
            ).fetchone()

    def merge_queue(self) -> PostgresMergeQueue:
        # Give long-running tests a dedicated connection. Worker heartbeats
        # must never wait for this store's RLock during the integration run.
        return PostgresMergeQueue(PostgresStateStore(self.dsn))

    def authoritative_report(self, task_id: str) -> Report | None:
        return self._attempts.authoritative_report(task_id)

    def count_reports(self, task_id: str) -> int:
        """Number of reports persisted for ``task_id`` (all attempts)."""
        with self._lock:
            return schedule_persistence.fetch_report_count(
                self.connection().execute, "%s", task_id
            )

    def latest_report(self, task_id: str) -> Report | None:
        with self._lock:
            authoritative = self._attempts.authoritative_report(task_id)
            if authoritative is not None:
                return authoritative
            row = self.connection().execute(
                "SELECT payload FROM reports WHERE task_id=%s ORDER BY id DESC LIMIT 1",
                (task_id,),
            ).fetchone()
        return Report.model_validate_json(row["payload"]) if row else None

    def latest_reports(self) -> list[Report]:
        with self._lock:
            rows = self.connection().execute(
                "SELECT payload FROM reports ORDER BY id"
            ).fetchall()
            authoritative_reports = self._attempts.authoritative_reports()
        latest: dict[str, Report] = {}
        for row in rows:
            report = Report.model_validate_json(row["payload"])
            latest[report.task_id] = report
        for report in authoritative_reports:
            latest[report.task_id] = report
        return list(latest.values())

    def add_token_usage(self, level: int, tokens: int) -> None:
        with self._lock:
            connection = self.connection()
            with connection.transaction():
                connection.execute(
                    "INSERT INTO token_usage(level,tokens) VALUES(%s,%s)",
                    (level, tokens),
                )

    def total_tokens_by_level(self, level: int) -> int:
        with self._lock:
            row = self.connection().execute(
                "SELECT COALESCE(SUM(tokens),0) AS total FROM token_usage WHERE level=%s",
                (level,),
            ).fetchone()
        return int(row["total"])

    def all_tasks(self) -> list[Task]:
        with self._lock:
            rows = self.connection().execute(
                "SELECT payload FROM tasks ORDER BY insertion_id"
            ).fetchall()
        return [Task.model_validate_json(row["payload"]) for row in rows]

    def latest_tokens_by_task(self) -> dict[str, int]:
        return {report.task_id: int(report.tokens_used) for report in self.latest_reports()}

    def upsert_vector_entry(
        self,
        *,
        source: str,
        ref: str,
        title: str,
        body: str,
        dim: int,
        embedding: bytes,
    ) -> None:
        with self._lock:
            connection = self.connection()
            with connection.transaction():
                connection.execute(
                    "INSERT INTO vector_entries(source,ref,title,body,dim,embedding) "
                    "VALUES(%s,%s,%s,%s,%s,%s) ON CONFLICT(source,ref) DO UPDATE SET "
                    "id=nextval(pg_get_serial_sequence('vector_entries','id')::regclass), "
                    "title=EXCLUDED.title,body=EXCLUDED.body,dim=EXCLUDED.dim, "
                    "embedding=EXCLUDED.embedding",
                    (source, ref, title, body, dim, embedding),
                )

    def vector_rows(self, dim: int | None = None) -> list[VectorRow]:
        with self._lock:
            if dim is None:
                rows = self.connection().execute(
                    "SELECT source,ref,title,body,dim,embedding FROM vector_entries ORDER BY id"
                ).fetchall()
            else:
                rows = self.connection().execute(
                    "SELECT source,ref,title,body,dim,embedding FROM vector_entries "
                    "WHERE dim=%s ORDER BY id",
                    (dim,),
                ).fetchall()
        return [
            VectorRow(
                source=row["source"],
                ref=row["ref"],
                title=row["title"],
                body=row["body"],
                dim=int(row["dim"]),
                embedding=bytes(row["embedding"]),
            )
            for row in rows
        ]

    def table_names(self) -> tuple[str, ...]:
        with self._lock:
            rows = self.connection().execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema=current_schema() AND table_type='BASE TABLE' "
                "AND table_name <> 'state_store_migrations' ORDER BY table_name"
            ).fetchall()
        return tuple(row["table_name"] for row in rows)

    @asynccontextmanager
    async def open_checkpointer(self) -> AsyncIterator[object]:
        from orchestrator.memory.postgres_checkpointer import (
            open_postgres_checkpointer,
        )

        async with open_postgres_checkpointer(self.dsn) as checkpointer:
            yield checkpointer
