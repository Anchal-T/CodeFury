"""Durable coordinator-side worker-node assignment reservations."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Self
from uuid import uuid4

from orchestrator.execution.execution_store_models import (
    TERMINAL_STATES,
    canonical_request,
)
from orchestrator.execution.executor import (
    ExecutionConflictError,
    ExecutionNotFoundError,
    ExecutionRequest,
    ExecutionResult,
)
from orchestrator.execution.node_registry import WorkerNodeStatus
from orchestrator.execution.scheduler import NoCapacityError, NodeScheduler
from orchestrator.execution.serialization import (
    execution_request_from_json,
    execution_result_from_json,
    execution_result_to_json,
)

__all__ = [
    "AssignmentStore",
    "NoCapacityError",
    "PendingReviewDelivery",
    "StoredAssignment",
]

_NONTERMINAL_STATES = ("reserved", "unknown", "queued", "running")
_ALLOWED_STATES = frozenset((*_NONTERMINAL_STATES, *TERMINAL_STATES))


@dataclass(frozen=True)
class StoredAssignment:
    execution_id: str
    request: ExecutionRequest
    request_hash: str
    node_id: str
    base_url: str
    service_id: str
    remote_execution_id: str | None
    state: str
    result: ExecutionResult | None
    created_at: str
    updated_at: str
    started_at: str | None
    completed_at: str | None


@dataclass(frozen=True)
class PendingReviewDelivery:
    repo_id: str
    task_id: str
    attempt: int
    retry: bool
    node_id: str
    base_url: str
    service_id: str
    created_at: str


class AssignmentStore:
    """Persist scheduler choices before remote work is submitted."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection: sqlite3.Connection | None = None
        try:
            self._connection = sqlite3.connect(
                str(self.path), check_same_thread=False, timeout=30
            )
            self._connection.row_factory = sqlite3.Row
            self._connection.execute("PRAGMA busy_timeout=30000")
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA synchronous=FULL")
            self._initialize_schema(self._connection)
        except Exception:
            self.close()
            raise

    @staticmethod
    def _initialize_schema(connection: sqlite3.Connection) -> None:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS distributed_assignments (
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
            );
            CREATE INDEX IF NOT EXISTS distributed_assignments_node_state
                ON distributed_assignments(node_id, state);
            CREATE TABLE IF NOT EXISTS assignment_reviews (
                repo_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                retry INTEGER NOT NULL CHECK (retry IN (0, 1)),
                previous_commit_sha TEXT,
                created_at TEXT NOT NULL,
                PRIMARY KEY(repo_id, task_id, attempt)
            );
            CREATE TRIGGER IF NOT EXISTS assignment_review_immutable
            BEFORE UPDATE ON assignment_reviews
            BEGIN
                SELECT RAISE(ABORT, 'assignment review decision is immutable');
            END;
            CREATE TABLE IF NOT EXISTS pending_assignment_reviews (
                repo_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                retry INTEGER NOT NULL CHECK (retry IN (0, 1)),
                node_id TEXT NOT NULL,
                base_url TEXT NOT NULL,
                service_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY(repo_id, task_id, attempt)
            );
            """
        )

    def reserve_or_get(
        self,
        request: ExecutionRequest,
        candidates: Sequence[WorkerNodeStatus],
        runtime: str,
    ) -> StoredAssignment:
        with self._transaction() as connection:
            return self.reserve_or_get_on(connection, request, candidates, runtime)

    @property
    def admission_enabled(self) -> bool:
        """Local assignments are not subject to shared admission limits."""
        return False

    def _check_admission(self, connection, request: ExecutionRequest) -> None:
        """Local SQLite has no shared admission policy."""

    def reserve_or_get_on(
        self, connection,
        request: ExecutionRequest,
        candidates: Sequence[WorkerNodeStatus],
        runtime: str,
    ) -> StoredAssignment:
        request_json, request_hash = canonical_request(request)
        existing = connection.execute(
            "SELECT * FROM distributed_assignments "
            "WHERE repo_id=? AND task_id=? AND attempt=?",
            (request.repo_id, request.task_id, request.attempt),
        ).fetchone()
        if existing is not None:
            if existing["request_hash"] != request_hash:
                raise ExecutionConflictError(
                    "an assignment already exists for this repository, task, and "
                    "attempt with different inputs"
                )
            return self.from_row(existing)

        if request.attempt > 1:
            authorization = connection.execute(
                "SELECT retry FROM assignment_reviews "
                "WHERE repo_id=? AND task_id=? AND attempt=?",
                (request.repo_id, request.task_id, request.attempt - 1),
            ).fetchone()
            if authorization is None or not bool(authorization["retry"]):
                raise ExecutionConflictError(
                    f"retry for task {request.task_id!r} was not authorized by review"
                )

        self._check_admission(connection, request)
        selected = NodeScheduler.select(
            candidates, runtime, self._loads_by_node(connection)
        )
        if not selected.service_id:
            raise ValueError(
                f"worker node {selected.node_id!r} has no service identity"
            )

        execution_id = str(uuid4())
        now = self.utc_now()
        connection.execute(
            "INSERT INTO distributed_assignments("
            "execution_id, repo_id, task_id, attempt, request_json, request_hash, "
            "node_id, base_url, service_id, state, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'reserved', ?, ?)",
            (
                execution_id,
                request.repo_id,
                request.task_id,
                request.attempt,
                request_json,
                request_hash,
                selected.node_id,
                selected.base_url,
                selected.service_id,
                now,
                now,
            ),
        )
        row = connection.execute(
            "SELECT * FROM distributed_assignments WHERE execution_id=?",
            (execution_id,),
        ).fetchone()
        assert row is not None
        return self.from_row(row)

    def get_by_id(self, execution_id: str) -> StoredAssignment | None:
        with self._lock:
            row = (
                self._conn()
                .execute(
                    "SELECT * FROM distributed_assignments WHERE execution_id=?",
                    (execution_id,),
                )
                .fetchone()
            )
        return self.from_row(row) if row is not None else None

    def get_for_request(
        self, repo_id: str, task_id: str, attempt: int
    ) -> StoredAssignment | None:
        with self._lock:
            row = (
                self._conn()
                .execute(
                    "SELECT * FROM distributed_assignments "
                    "WHERE repo_id=? AND task_id=? AND attempt=?",
                    (repo_id, task_id, attempt),
                )
                .fetchone()
            )
        return self.from_row(row) if row is not None else None

    def get_existing(self, request: ExecutionRequest) -> StoredAssignment | None:
        """Return a prior request assignment or reject changed inputs."""
        _, request_hash = canonical_request(request)
        assignment = self.get_for_request(
            request.repo_id, request.task_id, request.attempt
        )
        if assignment is not None and assignment.request_hash != request_hash:
            raise ExecutionConflictError(
                "an assignment already exists for this repository, task, and "
                "attempt with different inputs"
            )
        return assignment

    def pending_review(
        self, repo_id: str, task_id: str, attempt: int
    ) -> PendingReviewDelivery | None:
        with self._lock:
            row = (
                self._conn()
                .execute(
                    "SELECT * FROM pending_assignment_reviews "
                    "WHERE repo_id=? AND task_id=? AND attempt=?",
                    (repo_id, task_id, attempt),
                )
                .fetchone()
            )
        return _pending_review_from_row(row) if row is not None else None

    def pending_reviews(self) -> list[PendingReviewDelivery]:
        with self._lock:
            rows = (
                self._conn()
                .execute(
                    "SELECT * FROM pending_assignment_reviews "
                    "ORDER BY created_at, repo_id, task_id, attempt"
                )
                .fetchall()
            )
        return [_pending_review_from_row(row) for row in rows]

    def mark_review_delivered(self, repo_id: str, task_id: str, attempt: int) -> bool:
        with self._transaction() as connection:
            cursor = connection.execute(
                "DELETE FROM pending_assignment_reviews "
                "WHERE repo_id=? AND task_id=? AND attempt=?",
                (repo_id, task_id, attempt),
            )
            return cursor.rowcount == 1

    def loads_by_node(self) -> dict[str, int]:
        with self._lock:
            return self._loads_by_node(self._conn())

    def bind_remote_execution_id(self, execution_id: str, remote_id: str) -> None:
        if not isinstance(remote_id, str) or not remote_id:
            raise ValueError("remote execution ID must be a nonempty string")
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT remote_execution_id, state, result_json "
                "FROM distributed_assignments WHERE execution_id=?",
                (execution_id,),
            ).fetchone()
            if row is None:
                raise ExecutionNotFoundError(f"assignment {execution_id!r} not found")
            existing_id = row["remote_execution_id"]
            if existing_id is not None and existing_id != remote_id:
                raise ExecutionConflictError(
                    "assignment is already bound to a different remote execution ID"
                )
            if row["state"] in TERMINAL_STATES:
                if not row["result_json"]:
                    raise ExecutionConflictError(
                        "terminal assignment has no durable result to validate"
                    )
                result = execution_result_from_json(json.loads(row["result_json"]))
                if result.execution_id != remote_id:
                    raise ExecutionConflictError(
                        "terminal result execution ID does not match remote execution ID"
                    )
            if existing_id is None:
                connection.execute(
                    "UPDATE distributed_assignments SET remote_execution_id=?, "
                    "updated_at=? WHERE execution_id=?",
                    (remote_id, self.utc_now(), execution_id),
                )

    def set_state(
        self,
        execution_id: str,
        state: str,
        result: ExecutionResult | None = None,
    ) -> None:
        if state not in _ALLOWED_STATES:
            raise ValueError(f"unsupported assignment state: {state!r}")
        if state not in TERMINAL_STATES and result is not None:
            raise ValueError(
                "execution results can only be persisted with terminal states"
            )
        if state in TERMINAL_STATES:
            if result is None:
                raise ValueError("terminal assignment state requires a durable result")
            if result.state != state:
                raise ValueError(
                    "terminal assignment state must match the result state"
                )

        result_json = (
            _json_dumps(execution_result_to_json(result))
            if result is not None
            else None
        )
        now = self.utc_now()
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT state, result_json, remote_execution_id "
                "FROM distributed_assignments WHERE execution_id=?",
                (execution_id,),
            ).fetchone()
            if row is None:
                raise ExecutionNotFoundError(f"assignment {execution_id!r} not found")

            if row["state"] in TERMINAL_STATES:
                if state != row["state"]:
                    raise ExecutionConflictError(
                        "terminal assignment state cannot be changed or downgraded"
                    )
                if result_json != row["result_json"]:
                    raise ExecutionConflictError(
                        "terminal assignment result is immutable"
                    )
                return

            if state in TERMINAL_STATES and row["remote_execution_id"] is not None:
                assert result is not None
                if result.execution_id != row["remote_execution_id"]:
                    raise ExecutionConflictError(
                        "terminal result execution ID does not match bound remote "
                        "execution ID"
                    )

            if result_json is None:
                cursor = connection.execute(
                    "UPDATE distributed_assignments SET state=?, updated_at=?, "
                    "started_at=CASE WHEN ?='running' AND started_at IS NULL "
                    "THEN ? ELSE started_at END "
                    "WHERE execution_id=?",
                    (state, now, state, now, execution_id),
                )
            else:
                cursor = connection.execute(
                    "UPDATE distributed_assignments SET state=?, result_json=?, "
                    "updated_at=?, started_at=CASE WHEN ?='running' "
                    "AND started_at IS NULL THEN ? ELSE started_at END, "
                    "completed_at=CASE WHEN ? IN ('succeeded','failed','timed_out',"
                    "'cancelled') AND completed_at IS NULL THEN ? ELSE completed_at END "
                    "WHERE execution_id=?",
                    (state, result_json, now, state, now, state, now, execution_id),
                )
            if cursor.rowcount != 1:
                raise ExecutionNotFoundError(f"assignment {execution_id!r} not found")

    def release_unsubmitted(self, execution_id: str) -> bool:
        """Release only a reservation known not to have reached a worker."""
        with self._transaction() as connection:
            cursor = connection.execute(
                "DELETE FROM distributed_assignments "
                "WHERE execution_id=? AND state='reserved' "
                "AND remote_execution_id IS NULL",
                (execution_id,),
            )
            return cursor.rowcount == 1

    def resolve_review(
        self, repo_id: str, task_id: str, attempt: int, retry: bool
    ) -> None:
        if not isinstance(retry, bool):
            raise TypeError("retry must be a boolean")
        with self._transaction() as connection:
            assignment = connection.execute(
                "SELECT state, result_json, node_id, base_url, service_id "
                "FROM distributed_assignments "
                "WHERE repo_id=? AND task_id=? AND attempt=?",
                (repo_id, task_id, attempt),
            ).fetchone()
            if assignment is None:
                raise ExecutionNotFoundError(
                    f"assignment for task {task_id!r}, attempt {attempt} not found"
                )
            if assignment["state"] not in TERMINAL_STATES:
                raise RuntimeError("assignment is not terminal")

            previous_commit_sha = None
            if assignment["result_json"]:
                result = execution_result_from_json(
                    json.loads(assignment["result_json"])
                )
                previous_commit_sha = result.commit_sha

            previous_review = connection.execute(
                "SELECT retry FROM assignment_reviews "
                "WHERE repo_id=? AND task_id=? AND attempt=?",
                (repo_id, task_id, attempt),
            ).fetchone()
            if previous_review is not None:
                if bool(previous_review["retry"]) != retry:
                    raise RuntimeError(
                        "review decision conflicts with persisted decision"
                    )
                return
            now = self.utc_now()
            connection.execute(
                "INSERT INTO assignment_reviews("
                "repo_id, task_id, attempt, retry, previous_commit_sha, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    repo_id,
                    task_id,
                    attempt,
                    int(retry),
                    previous_commit_sha,
                    now,
                ),
            )
            connection.execute(
                "INSERT INTO pending_assignment_reviews("
                "repo_id, task_id, attempt, retry, node_id, base_url, service_id, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    repo_id,
                    task_id,
                    attempt,
                    int(retry),
                    assignment["node_id"],
                    assignment["base_url"],
                    assignment["service_id"],
                    now,
                ),
            )

    def retry_context(
        self, repo_id: str, task_id: str, next_attempt: int
    ) -> tuple[bool, str | None]:
        if next_attempt <= 1:
            return False, None
        with self._lock:
            return self.retry_context_on(
                self._conn(), repo_id, task_id, next_attempt
            )

    @staticmethod
    def retry_context_on(
        connection, repo_id: str, task_id: str, next_attempt: int
    ) -> tuple[bool, str | None]:
        if next_attempt <= 1:
            return False, None
        row = connection.execute(
            "SELECT retry, previous_commit_sha FROM assignment_reviews "
            "WHERE repo_id=? AND task_id=? AND attempt=?",
            (repo_id, task_id, next_attempt - 1),
        ).fetchone()
        if row is None:
            return False, None
        return bool(row["retry"]), row["previous_commit_sha"]

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            connection = self._conn()
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
            except BaseException:
                connection.rollback()
                raise
            else:
                try:
                    connection.commit()
                except BaseException:
                    connection.rollback()
                    raise

    @staticmethod
    def _loads_by_node(connection: sqlite3.Connection) -> dict[str, int]:
        rows = connection.execute(
            "SELECT node_id, COUNT(*) AS assignment_count "
            "FROM distributed_assignments "
            "WHERE state IN ('reserved', 'unknown', 'queued', 'running') "
            "GROUP BY node_id"
        ).fetchall()
        return {row["node_id"]: row["assignment_count"] for row in rows}

    @staticmethod
    def from_row(row: sqlite3.Row) -> StoredAssignment:
        result = (
            execution_result_from_json(json.loads(row["result_json"]))
            if row["result_json"]
            else None
        )
        return StoredAssignment(
            execution_id=row["execution_id"],
            request=execution_request_from_json(json.loads(row["request_json"])),
            request_hash=row["request_hash"],
            node_id=row["node_id"],
            base_url=row["base_url"],
            service_id=row["service_id"],
            remote_execution_id=row["remote_execution_id"],
            state=row["state"],
            result=result,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
        )

    def _conn(self) -> sqlite3.Connection:
        if self._connection is None:
            raise RuntimeError("assignment store is closed")
        return self._connection

    @staticmethod
    def utc_now() -> str:
        return datetime.now(UTC).isoformat(timespec="milliseconds")

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _pending_review_from_row(row: sqlite3.Row) -> PendingReviewDelivery:
    return PendingReviewDelivery(
        repo_id=row["repo_id"],
        task_id=row["task_id"],
        attempt=row["attempt"],
        retry=bool(row["retry"]),
        node_id=row["node_id"],
        base_url=row["base_url"],
        service_id=row["service_id"],
        created_at=row["created_at"],
    )


def _json_dumps(payload: dict) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
