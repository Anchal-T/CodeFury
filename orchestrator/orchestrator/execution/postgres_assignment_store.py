"""PostgreSQL-backed coordinator assignment store.

This adapter keeps the AssignmentStore API while making the relational rows
shared across coordinator processes. Reservation mutations use a transaction
advisory lock so capacity selection and idempotency checks are serialized.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Self

from orchestrator.execution import postgres_admission
from orchestrator.execution.assignment_store import AssignmentStore

_SCHEMA_VERSION = 3
_RESERVATION_LOCK_KEY = 0x434F444546555259


class _PostgresConnection:
    """Small placeholder adapter for the shared SQLite-compatible operations."""

    def __init__(self, connection) -> None:
        self.connection = connection

    def execute(self, query: str, params=()):
        return self.connection.execute(query.replace("?", "%s"), params)

    def commit(self) -> None:
        self.connection.commit()

    def rollback(self) -> None:
        self.connection.rollback()


class PostgresAssignmentStore(AssignmentStore):
    """Persist distributed assignments in a shared PostgreSQL database."""

    def __init__(self, dsn: str, *, schema: str = "public") -> None:
        if not isinstance(dsn, str) or not dsn.strip():
            raise ValueError("PostgreSQL DSN must be nonempty")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", schema):
            raise ValueError("PostgreSQL schema must be a simple SQL identifier")
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise RuntimeError(
                "PostgreSQL assignment storage requires psycopg 3"
            ) from exc

        self.dsn = dsn
        self.schema = schema
        self.path: Path | None = None
        self._lock = threading.RLock()
        self._connection = None
        try:
            connection = psycopg.connect(
                dsn, row_factory=dict_row, autocommit=True
            )
            self._connection = connection
            connection.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
            connection.execute(f'SET search_path TO "{schema}"')
            self._initialize_schema(connection)
            connection.commit()
        except Exception:
            self.close()
            raise

    @staticmethod
    def _initialize_schema(connection) -> None:
        with connection.transaction():
            connection.execute(
                "SELECT pg_advisory_xact_lock(%s)", (_RESERVATION_LOCK_KEY,)
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS assignment_schema_version ("
                "singleton SMALLINT PRIMARY KEY CHECK (singleton = 1), "
                "version INTEGER NOT NULL)"
            )
            row = connection.execute(
                "SELECT version FROM assignment_schema_version WHERE singleton=1"
            ).fetchone()
            if row is not None and row["version"] > _SCHEMA_VERSION:
                raise RuntimeError(
                    f"assignment schema version {row['version']} is newer than "
                    f"supported version {_SCHEMA_VERSION}"
                )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS distributed_assignments (
                    execution_id TEXT PRIMARY KEY,
                    repo_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    request_json TEXT NOT NULL,
                    request_hash TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    base_url TEXT NOT NULL,
                    service_id TEXT NOT NULL,
                    remote_execution_id TEXT,
                    state TEXT NOT NULL CHECK (
                        state IN ('reserved', 'unknown', 'queued', 'running',
                                  'succeeded', 'failed', 'timed_out', 'cancelled')
                    ),
                    result_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    UNIQUE(repo_id, task_id, attempt)
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS distributed_assignments_node_state "
                "ON distributed_assignments(node_id, state)"
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS assignment_reviews (
                    repo_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    retry SMALLINT NOT NULL CHECK (retry IN (0, 1)),
                    previous_commit_sha TEXT,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(repo_id, task_id, attempt)
                )"""
            )
            connection.execute(
                """CREATE OR REPLACE FUNCTION reject_assignment_review_update()
                RETURNS trigger AS $$
                BEGIN
                    RAISE EXCEPTION 'assignment review decision is immutable';
                END;
                $$ LANGUAGE plpgsql"""
            )
            trigger = connection.execute(
                """SELECT 1 FROM pg_trigger WHERE tgrelid =
                'assignment_reviews'::regclass AND tgname = %s AND NOT tgisinternal""",
                ("assignment_review_immutable",),
            ).fetchone()
            if trigger is None:
                connection.execute(
                    """CREATE TRIGGER assignment_review_immutable
                    BEFORE UPDATE ON assignment_reviews
                    FOR EACH ROW EXECUTE FUNCTION reject_assignment_review_update()"""
                )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS pending_assignment_reviews (
                    repo_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    retry SMALLINT NOT NULL CHECK (retry IN (0, 1)),
                    node_id TEXT NOT NULL,
                    base_url TEXT NOT NULL,
                    service_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(repo_id, task_id, attempt)
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS dispatch_outbox (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    repo_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    attempt INTEGER NOT NULL CHECK (attempt > 0),
                    immutable_payload TEXT NOT NULL,
                    payload_hash TEXT NOT NULL,
                    effective_payload TEXT,
                    effective_payload_hash TEXT,
                    assignment_id TEXT
                        REFERENCES distributed_assignments(execution_id)
                        ON DELETE SET NULL,
                    node_id TEXT,
                    base_url TEXT,
                    service_id TEXT,
                    remote_execution_id TEXT,
                    state TEXT NOT NULL CHECK (
                        state IN ('PENDING', 'CLAIMED', 'ACKNOWLEDGED',
                                  'RETRY_WAIT', 'UNKNOWN', 'REJECTED')
                    ),
                    claim_owner TEXT,
                    claim_generation BIGINT NOT NULL DEFAULT 0,
                    claim_expires_at TIMESTAMPTZ,
                    delivery_attempts INTEGER NOT NULL DEFAULT 0,
                    available_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
                    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
                    acknowledged_at TIMESTAMPTZ,
                    last_error TEXT,
                    error_kind TEXT,
                    UNIQUE(repo_id, task_id, attempt)
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS dispatch_outbox_claimable "
                "ON dispatch_outbox(state, available_at, created_at)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS dispatch_outbox_expired_claims "
                "ON dispatch_outbox(claim_expires_at) WHERE state = 'CLAIMED'"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS dispatch_outbox_task_attempt "
                "ON dispatch_outbox(task_id, attempt)"
            )
            connection.execute(
                """CREATE OR REPLACE FUNCTION reject_dispatch_payload_update()
                RETURNS trigger AS $$
                BEGIN
                    IF NEW.immutable_payload IS DISTINCT FROM OLD.immutable_payload
                       OR NEW.payload_hash IS DISTINCT FROM OLD.payload_hash
                       OR NEW.idempotency_key IS DISTINCT FROM OLD.idempotency_key
                       OR NEW.repo_id IS DISTINCT FROM OLD.repo_id
                       OR NEW.task_id IS DISTINCT FROM OLD.task_id
                       OR NEW.attempt IS DISTINCT FROM OLD.attempt THEN
                        RAISE EXCEPTION 'dispatch outbox intent is immutable';
                    END IF;
                    RETURN NEW;
                END;
                $$ LANGUAGE plpgsql"""
            )
            payload_guard = connection.execute(
                """SELECT 1 FROM pg_trigger WHERE tgrelid =
                'dispatch_outbox'::regclass AND tgname = %s AND NOT tgisinternal""",
                ("dispatch_outbox_immutable",),
            ).fetchone()
            if payload_guard is None:
                connection.execute(
                    """CREATE TRIGGER dispatch_outbox_immutable
                    BEFORE UPDATE ON dispatch_outbox
                    FOR EACH ROW EXECUTE FUNCTION reject_dispatch_payload_update()"""
                )
            connection.execute(postgres_admission.LIMITS_SCHEMA)
            if row is None:
                connection.execute(
                    "INSERT INTO assignment_schema_version(singleton, version) "
                    "VALUES (1, %s)",
                    (_SCHEMA_VERSION,),
                )
            elif row["version"] < _SCHEMA_VERSION:
                connection.execute(
                    "UPDATE assignment_schema_version SET version=%s WHERE singleton=1",
                    (_SCHEMA_VERSION,),
                )

    def enable_admission(self, global_slots: int, project_slots: int) -> None:
        with self._transaction() as connection:
            postgres_admission.configure(connection, global_slots, project_slots)

    @property
    def admission_enabled(self) -> bool:
        with self._lock:
            return self._conn().execute(
                "SELECT 1 FROM dispatch_admission_limits"
            ).fetchone() is not None

    def _check_admission(self, connection, request) -> None:
        if self.admission_enabled:
            postgres_admission.check_reservation(connection, request)

    @contextmanager
    def shared_transaction(self) -> Iterator[_PostgresConnection]:
        """Run caller SQL on this store's connection in one transaction.

        Used by the dispatch outbox so an assignment reservation, its
        binding, and the outbox transition commit atomically. The caller
        must not perform external work inside the block.
        """
        with self._transaction() as connection:
            yield connection

    def raw_connection(self):
        """Return the underlying psycopg connection (same package use)."""
        return self._raw_connection()

    @property
    def lock(self) -> threading.RLock:
        """Lock serializing access to the shared connection."""
        return self._lock

    @contextmanager
    def _transaction(self) -> Iterator[_PostgresConnection]:
        with self._lock:
            connection = self._raw_connection()
            with connection.transaction():
                connection.execute(
                    "SELECT pg_advisory_xact_lock(%s)", (_RESERVATION_LOCK_KEY,)
                )
                yield _PostgresConnection(connection)

    def _conn(self) -> _PostgresConnection:
        return _PostgresConnection(self._raw_connection())

    def _raw_connection(self):
        if self._connection is None:
            raise RuntimeError("assignment store is closed")
        return self._connection

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def __enter__(self) -> Self:
        return self
