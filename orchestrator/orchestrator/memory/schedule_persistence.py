"""Shared dependency and schedule-event SQL for both state stores.

SQLite (``?``) and PostgreSQL/psycopg (``%s``) both expose
``execute(sql, params)`` returning a cursor with ``fetchall()``/``rowcount``
and mapping-style rows, so each helper takes the caller's executor plus its
placeholder style and holds the only copy of these queries. Transaction and
locking policy stays with the stores: SQLite commits (and retries on lock
contention) around these calls; PostgreSQL wraps them in
``connection.transaction()``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from typing import Any

Executor = Callable[..., Any]


def _execute(execute: Executor, sql: str, params: tuple[Any, ...] = ()) -> Any:
    return execute(sql, params) if params else execute(sql)


def sync_task_dependencies(
    execute: Executor, placeholder: str, task_id: str,
    dependencies: Iterable[str],
) -> None:
    """Replace ``task_id``'s dependency rows with ``dependencies`` (deduped).

    Plain INSERT is safe: the rows for ``task_id`` were just deleted and the
    incoming ids are deduplicated, so no PK conflict can occur — which is
    what lets one implementation serve both placeholder styles.
    """
    _execute(
        execute,
        f"DELETE FROM task_dependencies WHERE task_id = {placeholder}",
        (task_id,),
    )
    for depends_on_id in dict.fromkeys(dependencies):
        _execute(
            execute,
            f"INSERT INTO task_dependencies (task_id, depends_on_id)"
            f" VALUES ({placeholder}, {placeholder})",
            (task_id, depends_on_id),
        )


def _payload_dependencies(payload: str) -> list[str]:
    data = json.loads(payload)
    dependencies = data.get("dependencies") if isinstance(data, dict) else None
    if not isinstance(dependencies, list):
        return []
    return [dep for dep in dependencies if isinstance(dep, str)]


def reconcile_task_dependencies(
    execute: Executor, placeholder: str,
    tasks: Iterable[tuple[str, str]],
) -> None:
    """Sync each task's dependency rows from its JSON payload (DELETE+INSERT).

    The payload is the source of truth, so rows for dependencies removed
    from a payload outside ``save_task`` are deleted, not just missing ones
    inserted. The caller commits once, making the whole reconciliation a
    single transaction; an empty ``tasks`` is a no-op.
    """
    for task_id, payload in tasks:
        sync_task_dependencies(
            execute, placeholder, task_id, _payload_dependencies(payload)
        )


def fetch_task_dependencies(
    execute: Executor, placeholder: str, task_id: str
) -> list[str]:
    """Task ids ``task_id`` depends on, sorted by dependency id."""
    rows = _execute(
        execute,
        f"SELECT depends_on_id FROM task_dependencies"
        f" WHERE task_id = {placeholder} ORDER BY depends_on_id",
        (task_id,),
    ).fetchall()
    return [row["depends_on_id"] for row in rows]


def fetch_dependents_of(
    execute: Executor, placeholder: str, task_id: str
) -> list[str]:
    """Task ids that depend on ``task_id``, sorted by task id."""
    rows = _execute(
        execute,
        f"SELECT task_id FROM task_dependencies"
        f" WHERE depends_on_id = {placeholder} ORDER BY task_id",
        (task_id,),
    ).fetchall()
    return [row["task_id"] for row in rows]


def fetch_ready_payloads(
    execute: Executor, placeholder: str, parent_id: str | None, *,
    order_by: str,
) -> list[Any]:
    """Payloads of pending tasks whose dependencies are all done.

    ``order_by`` is an internal constant (``t.rowid`` for SQLite,
    ``t.insertion_id`` for PostgreSQL), never caller input. A dependency
    that is missing (or not yet ``done``) blocks readiness.
    """
    query = "SELECT t.payload FROM tasks t WHERE t.status = 'pending'"
    params: tuple[Any, ...] = ()
    if parent_id is not None:
        query += f" AND t.parent_id = {placeholder}"
        params = (parent_id,)
    query += (
        " AND NOT EXISTS ("
        "SELECT 1 FROM task_dependencies td"
        " LEFT JOIN tasks dep ON dep.id = td.depends_on_id"
        " WHERE td.task_id = t.id AND (dep.id IS NULL OR dep.status <> 'done')"
        f") ORDER BY {order_by}"
    )
    rows = _execute(execute, query, params).fetchall()
    return [row["payload"] for row in rows]


def insert_schedule_event(
    execute: Executor, placeholder: str, task_id: str, attempt: int,
    event_type: str, outcome: str | None, base_sha: str | None,
) -> bool:
    """Insert one schedule event iff absent; return True iff inserted."""
    cursor = _execute(
        execute,
        "INSERT INTO task_schedule_events"
        " (task_id, attempt, event_type, outcome, base_sha)"
        f" VALUES ({placeholder}, {placeholder}, {placeholder},"
        f" {placeholder}, {placeholder})"
        " ON CONFLICT (task_id, attempt, event_type) DO NOTHING",
        (task_id, attempt, event_type, outcome, base_sha),
    )
    return cursor.rowcount == 1


def fetch_report_count(
    execute: Executor, placeholder: str, task_id: str
) -> int:
    """Number of reports persisted for ``task_id`` (all attempts)."""
    row = _execute(
        execute,
        f"SELECT COUNT(*) AS report_count FROM reports"
        f" WHERE task_id = {placeholder}",
        (task_id,),
    ).fetchone()
    return int(row["report_count"])


def fetch_schedule_events(
    execute: Executor, placeholder: str, task_ids: Sequence[str]
) -> list[dict[str, Any]]:
    """Recorded schedule events for ``task_ids``, ordered by
    (task_id, attempt, event_type)."""
    if not task_ids:
        return []
    placeholders = ", ".join(placeholder for _ in task_ids)
    rows = _execute(
        execute,
        "SELECT task_id, attempt, event_type, outcome, base_sha"
        f" FROM task_schedule_events WHERE task_id IN ({placeholders})"
        " ORDER BY task_id, attempt, event_type",
        tuple(task_ids),
    ).fetchall()
    return [
        {
            "task_id": row["task_id"],
            "attempt": int(row["attempt"]),
            "event_type": row["event_type"],
            "outcome": row["outcome"],
            "base_sha": row["base_sha"],
        }
        for row in rows
    ]
