"""Replayable execution timeline. Never write to the coordinator's tables."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime

# The dispatch outbox retains every intent and each final dispatch decision.
# Terminal assignment results cannot be changed or downgraded. Re-reading these
# facts (rather than advancing a timestamp cursor) also sees late commits.
_SOURCE = """
    SELECT d.event_id || ':' || e.kind AS event_id, d.repo_id, d.task_id,
           d.attempt, e.kind, e.occurred_at
    FROM dispatch_outbox d
    LEFT JOIN distributed_assignments a ON a.execution_id = d.assignment_id
    CROSS JOIN LATERAL (VALUES
        ('dispatch.requested', d.created_at),
        ('dispatch.acknowledged', d.acknowledged_at),
        ('dispatch.rejected', CASE WHEN d.state='REJECTED' THEN d.updated_at END),
        ('attempt.' || a.state, a.completed_at::timestamptz)
    ) AS e(kind, occurred_at)
    WHERE e.occurred_at IS NOT NULL
"""
_PHASE = {
    "dispatch.requested": 1,
    "dispatch.acknowledged": 2,
    "dispatch.rejected": 2,
    "attempt.succeeded": 3,
    "attempt.failed": 3,
    "attempt.cancelled": 3,
    "attempt.timed_out": 3,
}


def task_key(repo_id: str, task_id: str) -> str:
    """Keep local paths and task names out of Kafka, even in the record key."""
    return hashlib.sha256(json.dumps([repo_id, task_id]).encode()).hexdigest()


def _event(row) -> dict:
    return {
        "version": 1,
        "event_id": row["event_id"],
        "task_key": task_key(row["repo_id"], row["task_id"]),
        "attempt": row["attempt"],
        "kind": row["kind"],
        "occurred_at": row["occurred_at"].astimezone(UTC).isoformat(),
    }


def decode(key: bytes, value: bytes) -> dict:
    """Fail closed on unknown schemas; never persist or log the raw message."""
    try:
        event = json.loads(value)
        if (
            set(event) == {"version", "event_id", "task_key", "attempt", "kind", "occurred_at"}
            and type(event["version"]) is int
            and event["version"] == 1
            and event["kind"] in _PHASE
            and type(event["attempt"]) is int
            and 1 <= event["attempt"] <= 2**31 - 1
            and re.fullmatch(r"[a-f0-9]{64}", event["task_key"])
            and event["task_key"].encode() == key
            and re.fullmatch(r"[a-f0-9]{32}:" + re.escape(event["kind"]), event["event_id"])
            and datetime.fromisoformat(event["occurred_at"]).tzinfo is not None
        ):
            return event
    except (ValueError, TypeError, KeyError):
        pass
    raise ValueError("invalid execution timeline event")


class TimelineStore:
    """One dedicated autocommit connection. No transaction spans Kafka I/O."""

    def __init__(self, connection):
        if not connection.autocommit:
            raise ValueError("timeline requires a dedicated autocommit connection")
        self.db = connection
        with self.db.transaction():
            self.db.execute("SELECT pg_advisory_xact_lock(hashtext('codefury.timeline.v1'))")
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS timeline_publications (
                    event_id TEXT PRIMARY KEY,
                    published_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
                );
                CREATE TABLE IF NOT EXISTS execution_timeline (
                    group_id TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    task_key TEXT NOT NULL,
                    attempt INTEGER NOT NULL,
                    phase SMALLINT NOT NULL,
                    kind TEXT NOT NULL,
                    occurred_at TIMESTAMPTZ NOT NULL,
                    PRIMARY KEY(group_id, event_id)
                );
                CREATE INDEX IF NOT EXISTS execution_timeline_task
                    ON execution_timeline(group_id, task_key, attempt, phase);
            """)

    def pending(self, limit: int = 100) -> list[dict]:
        rows = self.db.execute(
            f"""
            SELECT e.* FROM ({_SOURCE}) e
            LEFT JOIN timeline_publications p USING (event_id)
            WHERE p.event_id IS NULL
            ORDER BY occurred_at, e.event_id LIMIT %s
            """,
            (limit,),
        ).fetchall()
        return [_event(row) for row in rows]

    def published(self, event_id: str) -> None:
        self.db.execute(
            "INSERT INTO timeline_publications(event_id) VALUES (%s) ON CONFLICT DO NOTHING",
            (event_id,),
        )

    def lag(self, group: str) -> dict:
        """Count missing source facts, not offsets (which also count duplicates)."""
        return self.db.execute(
            f"""
            SELECT count(*) AS source,
                   count(*) FILTER (WHERE p.event_id IS NULL) AS unpublished,
                   count(*) FILTER (WHERE t.event_id IS NULL) AS unprojected
            FROM ({_SOURCE}) e
            LEFT JOIN timeline_publications p USING (event_id)
            LEFT JOIN execution_timeline t ON t.event_id=e.event_id AND t.group_id=%s
            """,
            (group,),
        ).fetchone()

    def record(self, group: str, event: dict) -> None:
        self.db.execute(
            """
            INSERT INTO execution_timeline
                (group_id, event_id, task_key, attempt, phase, kind, occurred_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (group_id, event_id) DO NOTHING
            """,
            (
                group,
                event["event_id"],
                event["task_key"],
                event["attempt"],
                _PHASE[event["kind"]],
                event["kind"],
                event["occurred_at"],
            ),
        )

    def history(self, group: str, key: str) -> list[dict]:
        return self.db.execute(
            """
            SELECT attempt, kind, occurred_at, event_id FROM execution_timeline
            WHERE group_id=%s AND task_key=%s
            ORDER BY attempt, phase, event_id
            """,
            (group, key),
        ).fetchall()
