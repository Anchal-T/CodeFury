"""Real PostgreSQL coverage for the shared StateStore backend."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from orchestrator.contracts import Report, Task
from orchestrator.memory.postgres_store import PostgresStateStore

DSN = os.environ.get("TEST_POSTGRES_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="TEST_POSTGRES_DSN is not configured")


def _task(task_id: str, *, parent_id: str | None = None) -> Task:
    return Task(
        id=task_id,
        parent_id=parent_id,
        level=0,
        goal="persist this task",
        deliverable="shared state",
        status="pending",
    )


def _report(task_id: str, summary: str, tokens: int = 11) -> Report:
    return Report(
        task_id=task_id,
        agent="worker",
        summary=summary,
        tests_passed=True,
        tokens_used=tokens,
    )


def test_migrations_are_idempotent_and_restart_preserves_state() -> None:
    task_id = f"anc8-{uuid4().hex}"
    child_id = f"anc8-{uuid4().hex}"
    first = PostgresStateStore(DSN)
    first.init_schema()
    first.init_schema()
    task = _task(task_id)
    first.save_task(task)
    first.save_task(task)
    first.save_task(_task(child_id, parent_id=task_id))
    first.save_report(_report(task_id, "first"))
    latest = _report(task_id, "latest", 37)
    first.save_report(latest)
    level = 100000 + int(uuid4().hex[:4], 16)
    first.add_token_usage(level, 13)
    first.upsert_vector_entry(
        source="test",
        ref=task_id,
        title="initial",
        body="old",
        dim=2,
        embedding=b"old embedding",
    )
    first.upsert_vector_entry(
        source="test",
        ref=task_id,
        title="updated",
        body="new",
        dim=2,
        embedding=b"new embedding",
    )
    first.close()

    reopened = PostgresStateStore(DSN)
    try:
        reopened.init_schema()
        assert reopened.get_task(task_id) == task
        assert reopened.tasks_by_parent(task_id) == [_task(child_id, parent_id=task_id)]
        assert reopened.latest_report(task_id) == latest
        assert [report for report in reopened.latest_reports() if report.task_id == task_id] == [latest]
        assert reopened.latest_tokens_by_task()[task_id] == 37
        assert reopened.total_tokens_by_level(level) == 13
        assert [item for item in reopened.all_tasks() if item.id in {task_id, child_id}] == [
            task, _task(child_id, parent_id=task_id)
        ]
        vector = next(row for row in reopened.vector_rows(2) if row.ref == task_id)
        assert vector.embedding == b"new embedding"
        assert {
            "reports",
            "tasks",
            "token_usage",
            "vector_entries",
        }.issubset(set(reopened.table_names()))
    finally:
        reopened.close()


def test_concurrent_status_updates_preserve_task_fields() -> None:
    task_id = f"anc8-{uuid4().hex}"
    store = PostgresStateStore(DSN)
    store.init_schema()
    original = _task(task_id)
    store.save_task(original)
    statuses = ["in_progress", "review", "done", "failed"] * 8
    stores = [PostgresStateStore(DSN) for _ in statuses]
    try:
        with ThreadPoolExecutor(max_workers=8) as executor:
            list(
                executor.map(
                    lambda pair: pair[0].set_task_status(task_id, pair[1]),
                    zip(stores, statuses),
                )
            )
        current = store.get_task(task_id)
        assert current is not None
        assert current.status in set(statuses)
        assert current.goal == original.goal
        assert current.deliverable == original.deliverable
    finally:
        store.close()
        for connection in stores:
            connection.close()


def test_schema_rejects_a_future_migration_version() -> None:
    store = PostgresStateStore(DSN)
    store.init_schema()
    connection = store.connection()
    connection.execute(
        "INSERT INTO state_store_migrations(version) VALUES (999) ON CONFLICT DO NOTHING"
    )
    newer_store = PostgresStateStore(DSN)
    try:
        with pytest.raises(RuntimeError, match="newer than supported"):
            newer_store.init_schema()
    finally:
        connection.execute("DELETE FROM state_store_migrations WHERE version=999")
        newer_store.close()
        store.close()
