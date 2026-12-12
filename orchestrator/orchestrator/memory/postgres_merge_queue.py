"""Committed review tickets and one transaction at a time per Git target."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from orchestrator.contracts import Report, Task
from orchestrator.execution.attempt_heartbeat import AttemptLeaseLostError
from orchestrator.execution.merge_errors import MergeConflictError

if TYPE_CHECKING:
    from orchestrator.memory.postgres_store import PostgresStateStore

Publish = Callable[[Task, Report, int], None]


class PostgresMergeQueue:
    """A reviewer drains committed tickets in order up to its own, then returns.

    Each turn uses a fresh transaction and the existing attempt fence. Losing
    the connection drops the target lock and leaves the durable ticket queued.
    """

    def __init__(self, store: PostgresStateStore) -> None:
        self._store = store

    def publish(
        self,
        target: str,
        gate_digest: str,
        report: Report,
        attempt: int,
        apply: Publish,
    ) -> None:
        with self._store as store:
            with store.publication_guard(report, attempt, replay=True) as task:
                row = self._ticket(report)
                if row and row["target"] != target:
                    raise AttemptLeaseLostError("merge target changed since enqueue")
                if task.status != "review":
                    return self._replay(row, task, report, attempt, apply)
                if row is None:
                    # The guard locks the task across duplicate submissions.
                    row = (
                        store.connection()
                        .execute(
                            "INSERT INTO merge_queue(target,fencing_token,gate_digest) "
                            "VALUES (%s,%s,%s) RETURNING id",
                            (target, report.fencing_token, gate_digest),
                        )
                        .fetchone()
                    )

            # Commit admission before waiting for any integration tests. A
            # different reviewer may finish this ticket after a process crash.
            while self._drain_one(target, gate_digest, row["id"], apply):
                pass
            with store.publication_guard(report, attempt, replay=True) as task:
                self._replay(self._ticket(report), task, report, attempt, apply)

    def check_connection(self) -> None:
        # An idle transaction timeout during the tests drops both locks.
        # Verify this session is still alive immediately before Git CAS.
        self._store.connection().execute("SELECT 1")

    def _ticket(self, report: Report) -> dict | None:
        return (
            self._store.connection()
            .execute(
                "SELECT * FROM merge_queue WHERE fencing_token=%s",
                (report.fencing_token,),
            )
            .fetchone()
        )

    @staticmethod
    def _replay(
        row: dict | None, task: Task, report: Report, attempt: int, apply: Publish
    ) -> None:
        if task.status == "done" and (not row or row["outcome"] == "merged"):
            apply(task, report, attempt)  # Verify only, including pre-queue merges.
            return
        if task.status == "failed" and row is None:
            # A terminal pre-queue failure can be acknowledged but never republished.
            raise RuntimeError("previous publication failed")
        if task.status == "failed" and row:
            if row["outcome"] == "conflict":
                raise MergeConflictError(row["error"], row["conflicts"])
            if row["outcome"] == "rejected":
                raise RuntimeError(row["error"])
        raise AttemptLeaseLostError("no matching merge decision to replay")

    def _drain_one(
        self, target: str, digest: str, through: int, apply: Publish
    ) -> bool:
        conn = self._store.connection()
        with conn.transaction():
            # Never SKIP LOCKED here: later candidates must see the final tip
            # of every earlier publication on this target.
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (target,)
            )
            item = conn.execute(
                "SELECT q.id,q.gate_digest,a.attempt,r.payload "
                "FROM merge_queue q JOIN task_attempts a USING (fencing_token) "
                "JOIN reports r ON a.report_id=r.id "
                "WHERE q.target=%s AND q.outcome='queued' AND q.id<=%s "
                "ORDER BY q.id LIMIT 1 FOR UPDATE OF q",
                (target, through),
            ).fetchone()
            if item is None:
                return False
            self._decide(item, digest, apply)
            return item["id"] != through

    def _decide(self, item: dict, digest: str, apply: Publish) -> None:
        report = Report.model_validate_json(item["payload"])
        attempt = item["attempt"]
        outcome, error, conflicts = "merged", None, None
        task = None
        try:
            with self._store.publication_guard(report, attempt) as task:
                if item["gate_digest"] != digest:
                    raise AttemptLeaseLostError(
                        "queued review needs its original test configuration"
                    )
                try:
                    apply(task, report, attempt)
                except AttemptLeaseLostError:
                    raise
                except MergeConflictError as exc:
                    outcome, error, conflicts = (
                        "conflict",
                        str(exc),
                        exc.conflicted_files,
                    )
                except RuntimeError as exc:
                    outcome, error = "rejected", str(exc)
                self._store.set_task_status(
                    task.id, "done" if outcome == "merged" else "failed"
                )
        except AttemptLeaseLostError:
            if task is not None:
                # An interrupted checkout or ambiguous Git result needs replay,
                # not a terminal failure or a release of the worker workspace.
                raise
            outcome = "stale"  # A newer attempt owns the task. Leave it alone.
        self._store.connection().execute(
            "UPDATE merge_queue SET outcome=%s,error=%s,conflicts=%s WHERE id=%s",
            (outcome, error, conflicts, item["id"]),
        )
