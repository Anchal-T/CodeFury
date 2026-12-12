"""Durable PostgreSQL ownership leases and fenced attempt reports."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from orchestrator.contracts import Report, Task
from orchestrator.execution.attempt_heartbeat import AttemptLeaseLostError


@dataclass(frozen=True)
class AttemptLease:
    """Current ownership lease for one durable task attempt."""

    task_id: str
    attempt: int
    owner_id: str
    fencing_token: int
    lease_expires_at: datetime


class PostgresAttemptStore:
    """Attempt operations sharing a state store's connection and lock."""

    def __init__(self, connection_provider: Callable[[], Any], lock: Any) -> None:
        self._connection = connection_provider
        self._lock = lock

    def claim_attempt(
        self,
        task_id: str,
        attempt: int,
        owner_id: str,
        lease_seconds: int = 30,
    ) -> AttemptLease | None:
        """Claim one task attempt, or reclaim it only after its lease expires."""
        if not task_id.strip() or attempt < 1 or not owner_id.strip():
            raise ValueError("task_id, positive attempt, and owner_id are required")
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")

        connection = self._connection()
        with self._lock, connection.transaction():
            task_row = connection.execute(
                "SELECT payload FROM tasks WHERE id=%s FOR UPDATE", (task_id,)
            ).fetchone()
            if task_row is None:
                raise KeyError(f"unknown task id: {task_id}")

            # The task row lock serializes claims across attempt numbers; the
            # partial unique index is a database-level backstop.
            connection.execute(
                "UPDATE task_attempts SET state='expired' WHERE task_id=%s "
                "AND state='leased' AND lease_expires_at <= clock_timestamp()",
                (task_id,),
            )
            active = connection.execute(
                "SELECT 1 FROM task_attempts WHERE task_id=%s AND state='leased' "
                "AND lease_expires_at > clock_timestamp() LIMIT 1",
                (task_id,),
            ).fetchone()
            if active is not None:
                return None

            row = connection.execute(
                "INSERT INTO task_attempts(task_id,attempt,owner_id,fencing_token,"
                "lease_expires_at,state) VALUES(%s,%s,%s,"
                "nextval('task_attempt_fencing_token_seq'),"
                "clock_timestamp() + (%s * INTERVAL '1 second'),'leased') "
                "ON CONFLICT(task_id,attempt) DO UPDATE SET owner_id=EXCLUDED.owner_id,"
                "fencing_token=nextval('task_attempt_fencing_token_seq'),"
                "lease_expires_at=EXCLUDED.lease_expires_at,state='leased',report_id=NULL "
                "WHERE task_attempts.state='expired' "
                "RETURNING task_id,attempt,owner_id,fencing_token,lease_expires_at",
                (task_id, attempt, owner_id, lease_seconds),
            ).fetchone()
            if row is None:
                # A completed attempt is terminal and cannot be claimed again.
                return None

            _write_task_status(connection, task_row, "in_progress")
            return _attempt_lease(row)

    def heartbeat_attempt(
        self, lease: AttemptLease, lease_seconds: int = 30
    ) -> AttemptLease | None:
        """Extend only the current, still-unexpired owner/fencing token."""
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        connection = self._connection()
        with self._lock, connection.transaction():
            row = connection.execute(
                "UPDATE task_attempts SET lease_expires_at=clock_timestamp() + "
                "(%s * INTERVAL '1 second') WHERE task_id=%s AND attempt=%s "
                "AND owner_id=%s AND fencing_token=%s AND state='leased' "
                "AND lease_expires_at > clock_timestamp() "
                "RETURNING task_id,attempt,owner_id,fencing_token,lease_expires_at",
                (
                    lease_seconds,
                    lease.task_id,
                    lease.attempt,
                    lease.owner_id,
                    lease.fencing_token,
                ),
            ).fetchone()
        return _attempt_lease(row) if row else None

    def complete_attempt(
        self,
        lease: AttemptLease,
        report: Report,
        task_status: str | None = None,
    ) -> bool:
        """Atomically complete a valid lease and persist its report/status."""
        if report.task_id != lease.task_id:
            raise ValueError("report.task_id must match the leased task")
        connection = self._connection()
        with self._lock, connection.transaction():
            task_row = connection.execute(
                "SELECT payload FROM tasks WHERE id=%s FOR UPDATE", (lease.task_id,)
            ).fetchone()
            if task_row is None:
                raise KeyError(f"unknown task id: {lease.task_id}")

            updated_task = (
                _task_with_status(task_row["payload"], task_status)
                if task_status is not None
                else None
            )
            attempt_row = connection.execute(
                "UPDATE task_attempts SET state='completed' WHERE task_id=%s "
                "AND attempt=%s AND owner_id=%s AND fencing_token=%s "
                "AND state='leased' AND lease_expires_at > clock_timestamp() "
                "RETURNING task_id,attempt",
                (
                    lease.task_id,
                    lease.attempt,
                    lease.owner_id,
                    lease.fencing_token,
                ),
            ).fetchone()
            if attempt_row is None:
                return False

            report_row = connection.execute(
                "INSERT INTO reports(task_id,agent,tests_passed,tokens_used,payload) "
                "VALUES(%s,%s,%s,%s,%s) RETURNING id",
                (
                    report.task_id,
                    report.agent,
                    report.tests_passed,
                    report.tokens_used,
                    report.model_dump_json(),
                ),
            ).fetchone()
            connection.execute(
                "UPDATE task_attempts SET report_id=%s WHERE task_id=%s AND attempt=%s",
                (report_row["id"], lease.task_id, lease.attempt),
            )
            if updated_task is not None:
                _write_task_status(connection, task_row, updated_task.status, updated_task)
            return True

    @contextmanager
    def publication_guard(self, report: Report, attempt: int) -> Iterator[Task]:
        """Serialize against claim_attempt, including claims of a different attempt.

        Look at the newest fence *before* checking state. A completed report
        is no longer publishable once a newer owner exists, even mid-flight.
        """
        connection = self._connection()
        with self._lock, connection.transaction():
            task = connection.execute(
                "SELECT payload,status FROM tasks WHERE id=%s FOR UPDATE",
                (report.task_id,),
            ).fetchone()
            latest = connection.execute(
                "SELECT a.attempt,a.state,a.fencing_token,r.payload "
                "FROM task_attempts a LEFT JOIN reports r ON r.id=a.report_id "
                "WHERE a.task_id=%s ORDER BY a.fencing_token DESC LIMIT 1",
                (report.task_id,),
            ).fetchone()
            if (
                not task
                or task["status"] not in ("review", "done", "failed")
                or not latest
                or latest["state"] != "completed"
                or latest["attempt"] != attempt
                or latest["fencing_token"] != report.fencing_token
                or not latest["payload"]
                or Report.model_validate_json(latest["payload"]) != report
            ):
                raise AttemptLeaseLostError("stale or unverified publication refused")
            if task["status"] == "failed":
                # Reconcile a terminal decision only after verifying this exact
                # report and fence. Never re-enter Git publication on replay.
                raise RuntimeError("previous publication failed")
            yield Task.model_validate_json(task["payload"])

    def authoritative_report(self, task_id: str) -> Report | None:
        """Return the report attached to the task's highest completed fence."""
        with self._lock:
            row = self._connection().execute(
                "SELECT r.payload FROM task_attempts AS a JOIN reports AS r "
                "ON r.id=a.report_id WHERE a.task_id=%s AND a.state='completed' "
                "AND a.report_id IS NOT NULL ORDER BY a.fencing_token DESC LIMIT 1",
                (task_id,),
            ).fetchone()
        return Report.model_validate_json(row["payload"]) if row else None

    def authoritative_reports(self) -> list[Report]:
        """Return the highest completed fencing report for each task."""
        with self._lock:
            rows = self._connection().execute(
                "SELECT DISTINCT ON (a.task_id) r.payload FROM task_attempts AS a "
                "JOIN reports AS r ON r.id=a.report_id WHERE a.state='completed' "
                "AND a.report_id IS NOT NULL ORDER BY a.task_id,a.fencing_token DESC"
            ).fetchall()
        return [Report.model_validate_json(row["payload"]) for row in rows]


def _attempt_lease(row) -> AttemptLease:
    return AttemptLease(
        task_id=row["task_id"],
        attempt=int(row["attempt"]),
        owner_id=row["owner_id"],
        fencing_token=int(row["fencing_token"]),
        lease_expires_at=row["lease_expires_at"],
    )


def _task_with_status(payload: str, status: str) -> Task:
    task = Task.model_validate_json(payload)
    return Task.model_validate({**task.model_dump(), "status": status})


def _write_task_status(connection, task_row, status: str, task: Task | None = None) -> None:
    updated_task = task or _task_with_status(task_row["payload"], status)
    connection.execute(
        "UPDATE tasks SET insertion_id=nextval(pg_get_serial_sequence("
        "'tasks','insertion_id')::regclass), status=%s,payload=%s WHERE id=%s",
        (status, updated_task.model_dump_json(), updated_task.id),
    )
