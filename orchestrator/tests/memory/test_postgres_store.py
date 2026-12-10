"""Real PostgreSQL coverage for the shared StateStore backend."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from orchestrator.contracts import Report, Task
from orchestrator.memory.postgres_state_schema import _MIGRATIONS
from orchestrator.memory.postgres_store import PostgresStateStore

DSN = os.environ.get("TEST_POSTGRES_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="TEST_POSTGRES_DSN is not configured")


def _task(
    task_id: str,
    *,
    parent_id: str | None = None,
    dependencies: list[str] | None = None,
) -> Task:
    return Task(
        id=task_id,
        parent_id=parent_id,
        level=0,
        goal="persist this task",
        deliverable="shared state",
        dependencies=dependencies or [],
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
            "task_dependencies",
            "task_schedule_events",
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


def test_schema_version_matches_migration_count() -> None:
    store = PostgresStateStore(DSN)
    try:
        store.init_schema()
        version = store.connection().execute(
            "SELECT COALESCE(MAX(version), 0) AS version FROM state_store_migrations"
        ).fetchone()["version"]
        assert version == len(_MIGRATIONS)
        assert {"task_dependencies", "task_schedule_events"}.issubset(
            set(store.table_names())
        )
    finally:
        store.close()


def test_task_dependencies_sync_between_saves() -> None:
    prefix = f"anc106-{uuid4().hex}-"
    dep_a, dep_b, task_id = f"{prefix}a", f"{prefix}b", f"{prefix}task"
    store = PostgresStateStore(DSN)
    try:
        store.init_schema()
        task = _task(task_id, dependencies=[dep_b, dep_a, dep_b])
        store.save_task(task)
        assert store.task_dependencies(task_id) == [dep_a, dep_b]
        assert store.dependents_of(dep_a) == [task_id]
        assert store.dependents_of(dep_b) == [task_id]
        assert store.task_dependencies("missing") == []
        assert store.dependents_of("missing") == []

        store.save_task(_task(task_id, dependencies=[dep_b]))
        assert store.task_dependencies(task_id) == [dep_b]
        assert store.dependents_of(dep_a) == []

        store.save_task(_task(task_id, dependencies=[]))
        assert store.task_dependencies(task_id) == []

        # set_task_status goes through the payload, so dependencies survive.
        store.save_task(_task(task_id, dependencies=[dep_a]))
        store.set_task_status(task_id, "in_progress")
        assert store.task_dependencies(task_id) == [dep_a]
    finally:
        store.close()


def test_ready_tasks_matches_sqlite_semantics() -> None:
    prefix = f"anc106-{uuid4().hex}-"
    parent_id, other_parent = f"{prefix}parent", f"{prefix}other-parent"
    dep_done, dep_pending = f"{prefix}dep-done", f"{prefix}dep-pending"
    ghost = f"{prefix}ghost"

    store = PostgresStateStore(DSN)
    try:
        store.init_schema()
        store.save_task(_task(dep_done).model_copy(update={"status": "done"}))
        store.save_task(_task(dep_pending))
        store.save_task(
            _task(f"{prefix}dep-failed").model_copy(update={"status": "failed"})
        )
        store.save_task(_task(f"{prefix}free", parent_id=parent_id))
        store.save_task(
            _task(
                f"{prefix}satisfied",
                parent_id=parent_id,
                dependencies=[dep_done],
            )
        )
        store.save_task(
            _task(
                f"{prefix}blocked-pending",
                parent_id=parent_id,
                dependencies=[dep_pending],
            )
        )
        store.save_task(
            _task(
                f"{prefix}blocked-failed",
                parent_id=parent_id,
                dependencies=[f"{prefix}dep-failed"],
            )
        )
        store.save_task(
            _task(
                f"{prefix}blocked-missing",
                parent_id=parent_id,
                dependencies=[ghost],
            )
        )
        store.save_task(
            _task(f"{prefix}already-done", parent_id=parent_id).model_copy(
                update={"status": "done"}
            )
        )
        store.save_task(_task(f"{prefix}other", parent_id=other_parent))

        # dep-pending itself is pending with no dependencies, so it is ready
        # in the unfiltered list; pending/failed/missing deps otherwise block.
        # The shared test database may hold rows from other tests, so scope
        # the unfiltered assertion to this test's unique prefix.
        assert [
            t.id for t in store.ready_tasks() if t.id.startswith(prefix)
        ] == [
            dep_pending,
            f"{prefix}free",
            f"{prefix}satisfied",
            f"{prefix}other",
        ]
        assert [t.id for t in store.ready_tasks(parent_id=parent_id)] == [
            f"{prefix}free",
            f"{prefix}satisfied",
        ]
        assert [t.id for t in store.ready_tasks(parent_id=other_parent)] == [
            f"{prefix}other"
        ]
        assert store.ready_tasks(parent_id="nobody") == []

        store.set_task_status(dep_pending, "done")
        assert [t.id for t in store.ready_tasks(parent_id=parent_id)] == [
            f"{prefix}free",
            f"{prefix}satisfied",
            f"{prefix}blocked-pending",
        ]

        # A missing dependency does not count as done until it exists as done.
        store.save_task(_task(ghost).model_copy(update={"status": "done"}))
        assert [t.id for t in store.ready_tasks(parent_id=parent_id)] == [
            f"{prefix}free",
            f"{prefix}satisfied",
            f"{prefix}blocked-pending",
            f"{prefix}blocked-missing",
        ]
    finally:
        store.close()


def test_schedule_events_record_once_and_query() -> None:
    prefix = f"anc106-{uuid4().hex}-"
    task_id, other_id = f"{prefix}task", f"{prefix}other"
    store = PostgresStateStore(DSN)
    try:
        store.init_schema()
        assert store.schedule_events_for_tasks([]) == []
        assert store.schedule_events_for_tasks(["missing"]) == []

        assert store.record_dispatch_attempt(task_id, 1, "sha-1") is True
        assert store.record_dispatch_attempt(task_id, 1, "sha-other") is False
        assert store.record_completion_event(task_id, 1, "done") is True
        assert store.record_completion_event(task_id, 1, "failed") is False
        assert store.record_completion_event(other_id, 1, "failed") is True
        assert store.record_dispatch_attempt(other_id, 2, "sha-2") is True

        # First writer wins; ordered by (task_id, attempt, event_type).
        assert store.schedule_events_for_tasks([other_id, task_id]) == [
            {"task_id": other_id, "attempt": 1, "event_type": "completion",
             "outcome": "failed", "base_sha": None},
            {"task_id": other_id, "attempt": 2, "event_type": "dispatch",
             "outcome": None, "base_sha": "sha-2"},
            {"task_id": task_id, "attempt": 1, "event_type": "completion",
             "outcome": "done", "base_sha": None},
            {"task_id": task_id, "attempt": 1, "event_type": "dispatch",
             "outcome": None, "base_sha": "sha-1"},
        ]
        assert store.schedule_events_for_tasks([task_id]) == [
            {"task_id": task_id, "attempt": 1, "event_type": "completion",
             "outcome": "done", "base_sha": None},
            {"task_id": task_id, "attempt": 1, "event_type": "dispatch",
             "outcome": None, "base_sha": "sha-1"},
        ]
    finally:
        store.close()


def test_schedule_event_recording_admits_exactly_one_concurrent_caller() -> None:
    task_id = f"anc106-{uuid4().hex}-race"
    stores = [PostgresStateStore(DSN) for _ in range(8)]
    try:
        for store in stores:
            store.init_schema()
        with ThreadPoolExecutor(max_workers=8) as executor:
            dispatch_results = list(
                executor.map(
                    lambda store: store.record_dispatch_attempt(
                        task_id, 1, "sha"
                    ),
                    stores,
                )
            )
            completion_results = list(
                executor.map(
                    lambda store: store.record_completion_event(
                        task_id, 1, "done"
                    ),
                    stores,
                )
            )
        assert dispatch_results.count(True) == 1
        assert completion_results.count(True) == 1
        assert stores[0].schedule_events_for_tasks([task_id]) == [
            {"task_id": task_id, "attempt": 1, "event_type": "completion",
             "outcome": "done", "base_sha": None},
            {"task_id": task_id, "attempt": 1, "event_type": "dispatch",
             "outcome": None, "base_sha": "sha"},
        ]
    finally:
        for store in stores:
            store.close()
