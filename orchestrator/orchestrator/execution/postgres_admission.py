"""Bounded admission over existing dispatch intents, not a second scheduler."""

from __future__ import annotations

from orchestrator.execution.scheduler import NoCapacityError

# One durable policy per assignment schema. Changes require a coordinated
# rollout: an older or differently configured client cannot loosen the limits.
LIMITS_SCHEMA = """
CREATE TABLE IF NOT EXISTS dispatch_admission_limits (
    singleton SMALLINT PRIMARY KEY CHECK (singleton = 1),
    global_slots INTEGER NOT NULL CHECK (global_slots > 0),
    project_slots INTEGER NOT NULL CHECK (project_slots > 0 AND project_slots <= global_slots)
)
"""


def configure(connection, global_slots: int, project_slots: int) -> None:
    if not 0 < project_slots <= global_slots:
        raise ValueError("require 0 < project_slots <= global_slots")
    connection.execute(
        "INSERT INTO dispatch_admission_limits VALUES (1, ?, ?) ON CONFLICT (singleton) DO NOTHING",
        (global_slots, project_slots),
    )
    row = connection.execute(
        "SELECT global_slots, project_slots FROM dispatch_admission_limits WHERE singleton=1"
    ).fetchone()
    if (row["global_slots"], row["project_slots"]) != (global_slots, project_slots):
        raise ValueError("admission limits disagree with the shared PostgreSQL policy")


# Rank only ready, unbound intents. First remove the overflow from each
# project (repo_id), then take the global window. An unknown remote outcome
# retains its slot. Already-bound redelivery never needs a second slot.
_WINDOW = """
WITH active AS (
    SELECT repo_id, count(*) AS used FROM distributed_assignments
    WHERE state IN ('reserved', 'queued', 'running', 'unknown')
    GROUP BY repo_id
), ready AS (
    SELECT d.event_id, d.repo_id, d.created_at,
           COALESCE((t.payload::jsonb ->> 'priority')::integer, 0) AS priority
    FROM dispatch_outbox d
    JOIN tasks t ON t.id = d.task_id
    WHERE d.assignment_id IS NULL
      AND (d.state = 'CLAIMED' OR (
          d.state IN ('PENDING', 'RETRY_WAIT', 'UNKNOWN') AND d.available_at <= now()
      ))
      AND t.status IN ('pending', 'in_progress')
      AND NOT EXISTS (
          SELECT 1 FROM task_dependencies td
          LEFT JOIN tasks dep ON dep.id = td.depends_on_id
          WHERE td.task_id = d.task_id AND (dep.id IS NULL OR dep.status <> 'done')
      )
      AND NOT EXISTS (
          SELECT 1 FROM task_schedule_events e
          WHERE e.task_id = d.task_id AND e.attempt = d.attempt
            AND e.event_type = 'completion'
      )
      AND NOT EXISTS (
          SELECT 1 FROM task_attempts a WHERE a.task_id = d.task_id
            AND (a.attempt > d.attempt OR (a.attempt = d.attempt AND
                (a.state <> 'leased' OR a.lease_expires_at <= clock_timestamp())))
      )
), ranked AS (
    SELECT ready.*, row_number() OVER (
        PARTITION BY repo_id ORDER BY priority DESC, created_at, event_id
    ) AS position FROM ready
), admitted AS (
    SELECT ranked.* FROM ranked
    LEFT JOIN active USING (repo_id)
    WHERE position + COALESCE(active.used, 0) <= (
        SELECT project_slots FROM dispatch_admission_limits
    )
    ORDER BY priority DESC, created_at, event_id
    LIMIT (SELECT greatest(global_slots - COALESCE((SELECT sum(used) FROM active), 0), 0)
           FROM dispatch_admission_limits)
)
"""

# Claims are hints, not reservations. Preserve the existing recovery path for
# pinned assignments even when the admission window is full.
CLAIM_READY = (
    _WINDOW
    + """
SELECT d.* FROM dispatch_outbox d
LEFT JOIN admitted a ON d.event_id = a.event_id
WHERE d.repo_id = %s AND (d.assignment_id IS NOT NULL OR a.event_id IS NOT NULL)
  AND ((d.state IN ('PENDING', 'RETRY_WAIT', 'UNKNOWN') AND d.available_at <= now())
       OR (d.state = 'CLAIMED' AND d.claim_expires_at <= now()))
ORDER BY d.assignment_id IS NULL, a.priority DESC, d.created_at, d.event_id
LIMIT %s FOR UPDATE OF d SKIP LOCKED
"""
)


def check_reservation(connection, request) -> None:
    """Recheck after taking the transaction-scoped assignment advisory lock."""
    row = connection.execute(
        _WINDOW
        + """
        SELECT 1 FROM admitted a JOIN dispatch_outbox d USING (event_id)
        WHERE d.repo_id=? AND d.task_id=? AND d.attempt=?
          AND d.state='CLAIMED' AND d.claim_expires_at > clock_timestamp()
        """,
        (request.repo_id, request.task_id, request.attempt),
    ).fetchone()
    if not row:
        raise NoCapacityError("waiting for a ready global and project admission slot")
