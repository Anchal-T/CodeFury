"""Tests for orchestrator.memory.store (SQLite WAL persistence)."""

import asyncio
import json
import sqlite3
import threading
from pathlib import Path
from typing import TypedDict

import pytest
from langgraph.constants import END, START
from langgraph.graph import StateGraph

from orchestrator.contracts import Report, Task
from orchestrator.memory.store import StateStore, VectorRow


def make_task(task_id: str = "t1", status: str = "pending") -> Task:
    return Task(
        id=task_id,
        parent_id=None,
        level=0,
        goal="do the thing",
        deliverable="a file",
        dependencies=[],
        status=status,
        assigned_to=None,
    )


def make_report(task_id: str = "t1") -> Report:
    return Report(
        task_id=task_id,
        agent=f"worker:{task_id}",
        summary="done",
        diff_ref=f"orchestrator/worker-{task_id}",
        tests_passed=True,
        tokens_used=0,
        blockers=[],
    )


@pytest.fixture()
def store(tmp_path: Path) -> StateStore:
    s = StateStore(tmp_path / "data" / "orchestrator.db")
    s.init_schema()
    yield s
    s.close()


def test_init_schema_creates_all_tables(store: StateStore) -> None:
    # The legacy stub `checkpoints` table is gone in Phase 5; SqliteSaver owns
    # its own checkpoints/writes tables, created lazily on first use.
    # The never-used `agents` table was removed (dead since Phase 2).
    assert set(store.table_names()) == {
        "tasks", "reports", "token_usage", "vector_entries",
        "task_dependencies", "task_schedule_events",
    }


def test_init_schema_drops_legacy_stub_checkpoints_table(tmp_path: Path) -> None:
    """Pre-Phase-5 databases carry a stub checkpoints table whose schema
    collides with SqliteSaver's; init_schema must clear exactly that shape."""
    db = tmp_path / "legacy.db"
    raw = sqlite3.connect(str(db))
    try:
        raw.execute(
            "CREATE TABLE checkpoints (thread_id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        raw.commit()
    finally:
        raw.close()

    store = StateStore(db)
    store.init_schema()
    try:
        assert "checkpoints" not in set(store.table_names())
    finally:
        store.close()


def test_init_schema_keeps_saver_checkpoints_table(store: StateStore) -> None:
    """Once the checkpointer has created its own tables, re-running
    init_schema must never drop them."""

    async def _touch() -> None:
        async with store.open_checkpointer() as saver:
            await saver.aget_tuple({"configurable": {"thread_id": "t"}})

    asyncio.run(_touch())
    store.init_schema()
    assert "checkpoints" in set(store.table_names())
    assert "writes" in set(store.table_names())


class _TrivialState(TypedDict, total=False):
    n: int


def _trivial_builder():
    builder = StateGraph(_TrivialState)
    builder.add_node("add", lambda state: {"n": state.get("n", 0) + 1})
    builder.add_edge(START, "add")
    builder.add_edge("add", END)
    return builder


def test_open_checkpointer_yields_shared_connection_saver(store: StateStore) -> None:
    from orchestrator.memory.checkpointer import SharedConnectionCheckpointer

    async def _probe() -> SharedConnectionCheckpointer:
        async with store.open_checkpointer() as saver:
            assert isinstance(saver, SharedConnectionCheckpointer)
            return saver

    assert isinstance(asyncio.run(_probe()), SharedConnectionCheckpointer)


def test_checkpointer_round_trip_survives_reopen(tmp_path: Path) -> None:
    """The whole point of Phase 5: a checkpoint written by one process is
    readable by a fresh StateStore on the same db file."""
    db = tmp_path / "data" / "cp.db"
    config = {"configurable": {"thread_id": "lead:t1"}}

    # First process: write a checkpoint through the store's checkpointer.
    async def _run_first() -> None:
        with StateStore(db) as store:
            store.init_schema()
            async with store.open_checkpointer() as saver:
                graph = _trivial_builder().compile(checkpointer=saver)
                await graph.ainvoke({"n": 1}, config)
            names = set(store.table_names())
            assert "checkpoints" in names

    asyncio.run(_run_first())

    # Second process: fresh StateStore reads the same thread.
    async def _run_second() -> dict:
        with StateStore(db) as reopened:
            reopened.init_schema()
            async with reopened.open_checkpointer() as saver:
                graph = _trivial_builder().compile(checkpointer=saver)
                snapshot = await graph.aget_state(config)
                return snapshot.values

    values = asyncio.run(_run_second())
    # The first process's completed run left n=2 (1 in, +1 in the node).
    assert values.get("n") == 2


def test_wal_mode_enabled(store: StateStore) -> None:
    mode = store.connection().execute("PRAGMA journal_mode").fetchone()[0]
    assert mode == "wal"


def test_task_round_trip(store: StateStore) -> None:
    task = make_task("t1")
    store.save_task(task)
    assert store.get_task("t1") == task
    assert store.get_task("missing") is None


def test_set_task_status_updates_row_and_payload(store: StateStore) -> None:
    store.save_task(make_task("t1"))
    store.set_task_status("t1", "review")
    row = store.connection().execute(
        "SELECT status FROM tasks WHERE id = 't1'"
    ).fetchone()
    assert row["status"] == "review"
    assert store.get_task("t1").status == "review"


def test_set_task_status_unknown_id_raises(store: StateStore) -> None:
    with pytest.raises(KeyError):
        store.set_task_status("nope", "review")


def test_latest_report_wins(store: StateStore) -> None:
    first = make_report("t1")
    second = make_report("t1").model_copy(update={"summary": "retry done"})
    store.save_report(first)
    store.save_report(second)
    assert store.latest_report("t1") == second
    assert store.latest_report("missing") is None


def test_report_columns_queryable(store: StateStore) -> None:
    store.save_report(make_report("t1"))
    row = store.connection().execute(
        "SELECT task_id, agent, tests_passed, tokens_used FROM reports"
    ).fetchone()
    assert row["task_id"] == "t1"
    assert row["agent"] == "worker:t1"
    assert row["tests_passed"] == 1
    assert row["tokens_used"] == 0


def test_db_file_created_in_missing_dir(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "nested" / "deep" / "x.db")
    store.init_schema()
    try:
        assert (tmp_path / "nested" / "deep" / "x.db").is_file()
    finally:
        store.close()


def test_save_task_retries_through_write_lock_contention(store: StateStore) -> None:
    """A second connection (the checkpoint saver) holding SQLite's write lock
    past one busy-timeout window must not lose a task save — StateStore
    retries through the contention instead of failing the run."""
    import threading
    import time

    raw = sqlite3.connect(str(store.db_path), check_same_thread=False, isolation_level=None)
    try:
        raw.execute("BEGIN IMMEDIATE")
        raw.execute("CREATE TABLE IF NOT EXISTS hold (x TEXT)")
        raw.execute("INSERT INTO hold VALUES ('locking')")

        errors: list[Exception] = []
        done = threading.Event()

        def do_save() -> None:
            try:
                store.save_task(make_task("contended"))
            except Exception as exc:  # noqa: BLE001 — asserted below
                errors.append(exc)
            finally:
                done.set()

        writer = threading.Thread(target=do_save)
        writer.start()
        time.sleep(4.0)  # longer than one busy_timeout window (3s)
        raw.execute("COMMIT")
        writer.join(timeout=15)

        assert done.is_set(), "save_task never completed"
        assert errors == [], f"save_task failed under contention: {errors}"
        assert store.get_task("contended") is not None
    finally:
        try:
            raw.execute("ROLLBACK")
        except sqlite3.OperationalError:
            pass
        raw.close()


def test_concurrent_writes_from_threads(store: StateStore) -> None:
    """Workers will run in threads (asyncio.to_thread); the store must cope."""
    import threading


    errors: list[Exception] = []

    def writer(prefix: str) -> None:
        try:
            for i in range(20):
                store.save_task(make_task(f"{prefix}-{i}"))
                store.save_report(make_report(f"{prefix}-{i}"))
        except Exception as exc:  # noqa: BLE001 — recorded and asserted below
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(f"w{n}",)) for n in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    tasks_count = store.connection().execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
    reports_count = store.connection().execute("SELECT COUNT(*) FROM reports").fetchone()[0]
    assert tasks_count == 80
    assert reports_count == 80


def test_set_task_status_atomic_under_mixed_concurrency(store: StateStore) -> None:
    """set_task_status is a read-modify-write; racing it against whole-object
    save_task calls must never corrupt the row or lose the task entirely."""
    import threading

    store.save_task(make_task("race-1"))
    errors: list[Exception] = []
    statuses = ("in_progress", "review", "failed", "done")

    def status_flipper() -> None:
        try:
            for n in range(60):
                store.set_task_status("race-1", statuses[n % len(statuses)])
        except Exception as exc:  # noqa: BLE001 — recorded and asserted below
            errors.append(exc)

    def object_saver() -> None:
        try:
            for _ in range(60):
                store.save_task(make_task("race-1", status="pending"))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=status_flipper), threading.Thread(target=object_saver)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    final = store.get_task("race-1")
    assert final is not None, "the raced task must survive"
    assert final.status in {"pending", *statuses}, (
        "row must always reflect one coherent write, never an interleaved one"
    )


def test_tasks_by_parent_returns_children_in_save_order(store: StateStore) -> None:
    from pathlib import Path as _P  # noqa: F401 — keep imports local to this test

    parent = Task(
        id="epic-1", parent_id=None, level=3, goal="g", deliverable="d",
        dependencies=[], status="review", assigned_to=None,
    )
    child_a = parent.model_copy(update={"id": "lead-a", "parent_id": "epic-1", "level": 2, "domain": "backend"})
    child_b = parent.model_copy(update={"id": "lead-b", "parent_id": "epic-1", "level": 2, "domain": "infra"})
    store.save_task(parent)
    store.save_task(child_a)
    store.save_task(child_b)

    children = store.tasks_by_parent("epic-1")
    assert [t.id for t in children] == ["lead-a", "lead-b"]
    assert all(t.parent_id == "epic-1" for t in children)
    assert store.tasks_by_parent("nobody") == []


def test_tasks_by_status_filters_across_parents(store: StateStore) -> None:
    lead_a = make_task("lead-a", status="pending_approval").model_copy(
        update={"parent_id": "epic-1", "level": 2, "domain": "backend"}
    )
    lead_b = make_task("lead-b", status="pending").model_copy(
        update={"parent_id": "epic-1", "level": 2, "domain": "infra"}
    )
    worker = make_task("w-1", status="pending")
    store.save_task(lead_a)
    store.save_task(lead_b)
    store.save_task(worker)

    approved = store.tasks_by_status("pending")
    assert [t.id for t in approved] == ["lead-b", "w-1"]
    waiting = store.tasks_by_status("pending_approval")
    assert [t.id for t in waiting] == ["lead-a"]
    assert store.tasks_by_status("done") == []


def test_save_task_syncs_dependencies_deduped_and_replaces_on_update(
    store: StateStore,
) -> None:
    store.save_task(make_task("dep-a"))
    store.save_task(make_task("dep-b"))
    task = make_task("t1").model_copy(
        update={"dependencies": ["dep-b", "dep-a", "dep-b"]}
    )
    store.save_task(task)
    # The dependency table is deduplicated; reads are sorted by id.
    assert store.task_dependencies("t1") == ["dep-a", "dep-b"]
    assert store.dependents_of("dep-a") == ["t1"]
    assert store.dependents_of("dep-b") == ["t1"]

    updated = task.model_copy(update={"dependencies": ["dep-b"]})
    store.save_task(updated)
    assert store.task_dependencies("t1") == ["dep-b"]
    assert store.dependents_of("dep-a") == []
    assert store.dependents_of("dep-b") == ["t1"]

    store.save_task(updated.model_copy(update={"dependencies": []}))
    assert store.task_dependencies("t1") == []
    assert store.dependents_of("dep-b") == []


def test_task_dependencies_and_dependents_of_are_sorted(store: StateStore) -> None:
    store.save_task(
        make_task("z").model_copy(update={"dependencies": ["a", "c"]})
    )
    store.save_task(make_task("y").model_copy(update={"dependencies": ["a"]}))
    store.save_task(
        make_task("x").model_copy(update={"dependencies": ["b", "a"]})
    )

    # Sorted by query key, not by insertion order or payload order.
    assert store.task_dependencies("x") == ["a", "b"]
    assert store.task_dependencies("y") == ["a"]
    assert store.dependents_of("a") == ["x", "y", "z"]
    assert store.dependents_of("c") == ["z"]
    assert store.task_dependencies("missing") == []
    assert store.dependents_of("missing") == []


def test_ready_tasks_requires_every_dependency_done(store: StateStore) -> None:
    dep_done = make_task("dep-done", status="done")
    dep_pending = make_task("dep-pending")
    dep_failed = make_task("dep-failed", status="failed")
    free = make_task("free").model_copy(update={"parent_id": "p1"})
    satisfied = make_task("satisfied").model_copy(
        update={"parent_id": "p1", "dependencies": ["dep-done"]}
    )
    blocked_pending = make_task("blocked-pending").model_copy(
        update={"parent_id": "p1", "dependencies": ["dep-pending"]}
    )
    blocked_failed = make_task("blocked-failed").model_copy(
        update={"parent_id": "p1", "dependencies": ["dep-failed"]}
    )
    blocked_missing = make_task("blocked-missing").model_copy(
        update={"parent_id": "p1", "dependencies": ["ghost"]}
    )
    already_done = make_task("already-done", status="done").model_copy(
        update={"parent_id": "p1"}
    )
    other_parent = make_task("other-parent").model_copy(
        update={"parent_id": "p2"}
    )
    for task in (
        dep_done, dep_pending, dep_failed, free, satisfied, blocked_pending,
        blocked_failed, blocked_missing, already_done, other_parent,
    ):
        store.save_task(task)

    # dep-pending itself is pending with no dependencies, so it is ready in
    # the unfiltered list; pending/failed/missing deps otherwise block, and
    # a non-pending task is never ready.
    assert [t.id for t in store.ready_tasks()] == [
        "dep-pending", "free", "satisfied", "other-parent",
    ]
    assert [t.id for t in store.ready_tasks(parent_id="p1")] == [
        "free", "satisfied",
    ]
    assert [t.id for t in store.ready_tasks(parent_id="p2")] == ["other-parent"]
    assert store.ready_tasks(parent_id="nobody") == []

    store.set_task_status("dep-pending", "done")
    assert [t.id for t in store.ready_tasks(parent_id="p1")] == [
        "free", "satisfied", "blocked-pending",
    ]

    # A missing dependency does not count as done until it exists as done.
    store.save_task(make_task("ghost", status="done"))
    assert [t.id for t in store.ready_tasks(parent_id="p1")] == [
        "free", "satisfied", "blocked-pending", "blocked-missing",
    ]


def test_init_schema_backfills_dependencies_from_legacy_payloads(
    tmp_path: Path,
) -> None:
    """Databases written before task_dependencies existed carry dependencies
    only in the JSON payload; init_schema must surface them in the table."""
    db = tmp_path / "legacy-deps.db"
    raw = sqlite3.connect(str(db))
    try:
        raw.execute(
            "CREATE TABLE tasks (id TEXT PRIMARY KEY, parent_id TEXT,"
            " level INTEGER NOT NULL, status TEXT NOT NULL,"
            " assigned_to TEXT, payload TEXT NOT NULL)"
        )

        def insert(task: Task, payload: str | None = None) -> None:
            raw.execute(
                "INSERT INTO tasks (id, parent_id, level, status, assigned_to, payload)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    task.id, task.parent_id, task.level, task.status,
                    task.assigned_to, payload or task.model_dump_json(),
                ),
            )

        insert(
            make_task("legacy-1").model_copy(
                update={"dependencies": ["dep-b", "dep-a", "dep-b"]}
            )
        )
        payload2 = json.loads(make_task("legacy-2").model_dump_json())
        payload2.pop("dependencies", None)
        insert(make_task("legacy-2"), json.dumps(payload2))
        insert(
            make_task("legacy-3").model_copy(update={"dependencies": ["dep-b"]})
        )
        raw.commit()
    finally:
        raw.close()

    store = StateStore(db)
    try:
        store.init_schema()
        store.init_schema()  # backfill is idempotent
        assert store.task_dependencies("legacy-1") == ["dep-a", "dep-b"]
        assert store.task_dependencies("legacy-2") == []
        assert store.task_dependencies("legacy-3") == ["dep-b"]
        assert store.dependents_of("dep-b") == ["legacy-1", "legacy-3"]
        # The payload itself is untouched by the backfill.
        assert store.get_task("legacy-1").dependencies == [
            "dep-b", "dep-a", "dep-b",
        ]
    finally:
        store.close()


def test_init_schema_reconciles_stale_task_dependencies(
    tmp_path: Path,
) -> None:
    """Audit #13: if a payload's dependencies are removed outside
    ``save_task``, the next ``init_schema`` must delete the stale
    ``task_dependencies`` rows the payload no longer lists."""
    store = StateStore(tmp_path / "stale-deps.db")
    try:
        store.init_schema()
        store.save_task(make_task("dep-a"))
        store.save_task(
            make_task("t1").model_copy(update={"dependencies": ["dep-a"]})
        )
        assert store.task_dependencies("t1") == ["dep-a"]

        # Rewrite the payload out-of-band, bypassing save_task's sync.
        payload = json.loads(store.get_task("t1").model_dump_json())
        payload["dependencies"] = []
        conn = store.connection()
        conn.execute(
            "UPDATE tasks SET payload = ? WHERE id = 't1'",
            (json.dumps(payload),),
        )
        conn.commit()
        assert store.task_dependencies("t1") == ["dep-a"]  # stale until reconciled

        store.init_schema()
        assert store.task_dependencies("t1") == []
        assert store.dependents_of("dep-a") == []
    finally:
        store.close()


def test_schedule_events_are_recorded_once_per_task_attempt(
    store: StateStore,
) -> None:
    assert store.record_dispatch_attempt("t1", 1, "sha-1") is True
    assert store.record_dispatch_attempt("t1", 1, "sha-other") is False
    assert store.record_completion_event("t1", 1, "done") is True
    assert store.record_completion_event("t1", 1, "failed") is False
    assert store.record_dispatch_attempt("t1", 2, "sha-2") is True
    assert store.record_completion_event("t1", 2, "failed") is True

    # First writer wins: the duplicate calls above changed nothing.
    assert store.schedule_events_for_tasks(["t1"]) == [
        {"task_id": "t1", "attempt": 1, "event_type": "completion",
         "outcome": "done", "base_sha": None},
        {"task_id": "t1", "attempt": 1, "event_type": "dispatch",
         "outcome": None, "base_sha": "sha-1"},
        {"task_id": "t1", "attempt": 2, "event_type": "completion",
         "outcome": "failed", "base_sha": None},
        {"task_id": "t1", "attempt": 2, "event_type": "dispatch",
         "outcome": None, "base_sha": "sha-2"},
    ]


def test_schedule_event_recording_admits_exactly_one_concurrent_caller(
    store: StateStore,
) -> None:
    errors: list[Exception] = []

    def run_concurrent(record) -> list[bool]:
        results: list[bool] = []

        def caller() -> None:
            try:
                results.append(record())
            except Exception as exc:  # noqa: BLE001 — asserted below
                errors.append(exc)

        threads = [threading.Thread(target=caller) for _ in range(16)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        return results

    dispatch_results = run_concurrent(
        lambda: store.record_dispatch_attempt("race-task", 1, "sha")
    )
    completion_results = run_concurrent(
        lambda: store.record_completion_event("race-task", 1, "done")
    )

    assert errors == []
    assert dispatch_results.count(True) == 1
    assert dispatch_results.count(False) == 15
    assert completion_results.count(True) == 1
    assert completion_results.count(False) == 15
    assert store.schedule_events_for_tasks(["race-task"]) == [
        {"task_id": "race-task", "attempt": 1, "event_type": "completion",
         "outcome": "done", "base_sha": None},
        {"task_id": "race-task", "attempt": 1, "event_type": "dispatch",
         "outcome": None, "base_sha": "sha"},
    ]


def test_schedule_events_for_tasks_orders_filters_and_skips_empty(
    store: StateStore,
) -> None:
    assert store.schedule_events_for_tasks([]) == []
    assert store.schedule_events_for_tasks(["missing"]) == []

    store.record_dispatch_attempt("t2", 1, "sha-t2")
    store.record_completion_event("t1", 2, "failed")
    store.record_dispatch_attempt("t1", 1, "sha-t1")
    store.record_completion_event("t1", 1, "done")
    store.record_completion_event("t2", 1, "done")

    expected_t1 = [
        {"task_id": "t1", "attempt": 1, "event_type": "completion",
         "outcome": "done", "base_sha": None},
        {"task_id": "t1", "attempt": 1, "event_type": "dispatch",
         "outcome": None, "base_sha": "sha-t1"},
        {"task_id": "t1", "attempt": 2, "event_type": "completion",
         "outcome": "failed", "base_sha": None},
    ]
    expected_t2 = [
        {"task_id": "t2", "attempt": 1, "event_type": "completion",
         "outcome": "done", "base_sha": None},
        {"task_id": "t2", "attempt": 1, "event_type": "dispatch",
         "outcome": None, "base_sha": "sha-t2"},
    ]

    # Ordered by (task_id, attempt, event_type), not insertion or input order.
    assert store.schedule_events_for_tasks(["t2", "t1"]) == (
        expected_t1 + expected_t2
    )
    assert store.schedule_events_for_tasks(["t2"]) == expected_t2
    # Duplicate input ids do not duplicate stored rows.
    assert store.schedule_events_for_tasks(["t1", "t1"]) == expected_t1


def test_token_usage_sums_per_level(store: StateStore) -> None:
    """BudgetTracker reads these sums; levels are counted independently."""
    store.add_token_usage(0, 100)
    store.add_token_usage(0, 50)
    store.add_token_usage(1, 25)
    assert store.total_tokens_by_level(0) == 150
    assert store.total_tokens_by_level(1) == 25
    assert store.total_tokens_by_level(2) == 0
    assert store.total_tokens_by_level(3) == 0


def test_all_tasks_returns_every_task_in_save_order(store: StateStore) -> None:
    parent = make_task("mgr-1").model_copy(update={"level": 1})
    child_a = make_task("w-a").model_copy(update={"parent_id": "mgr-1"})
    child_b = make_task("w-b").model_copy(update={"parent_id": "mgr-1"})
    store.save_task(child_b)
    store.save_task(parent)
    store.save_task(child_a)

    tasks = store.all_tasks()
    assert [t.id for t in tasks] == ["w-b", "mgr-1", "w-a"]


def test_latest_tokens_by_task_takes_last_report(store: StateStore) -> None:
    """Retries overwrite earlier usage in the display map: the latest report
    per task wins, matching latest_report()."""
    store.save_report(make_report("t1").model_copy(update={"tokens_used": 10}))
    store.save_report(make_report("t2").model_copy(update={"tokens_used": 30}))
    store.save_report(make_report("t1").model_copy(update={"tokens_used": 20}))

    assert store.latest_tokens_by_task() == {"t1": 20, "t2": 30}


# -- vector entries (Tier-3 semantic memory) ----------------------------------


def upsert_entry(store: StateStore, ref: str = "d.md", dim: int = 2, body: str = "b") -> None:
    store.upsert_vector_entry(
        source="knowledge",
        ref=ref,
        title=f"title {ref}",
        body=body,
        dim=dim,
        embedding=bytes([1]) * dim,
    )


def test_vector_row_round_trip(store: StateStore) -> None:
    store.upsert_vector_entry(
        source="report", ref="w-1", title="worker:w-1", body="did things",
        dim=4, embedding=b"\x00\x01\x02\x03",
    )
    rows = store.vector_rows()
    assert rows == [
        VectorRow(source="report", ref="w-1", title="worker:w-1", body="did things",
                  dim=4, embedding=b"\x00\x01\x02\x03")
    ]


def test_upsert_same_source_ref_replaces(store: StateStore) -> None:
    """Resume/retry must not duplicate entries — (source, ref) is the key."""
    upsert_entry(store, ref="d.md", body="old")
    upsert_entry(store, ref="d.md", body="new")
    rows = store.vector_rows()
    assert len(rows) == 1
    assert rows[0].body == "new"


def test_vector_rows_filter_by_dim(store: StateStore) -> None:
    """Mixed-dim histories never reach the ranking math."""
    upsert_entry(store, ref="a.md", dim=2)
    upsert_entry(store, ref="b.md", dim=4)
    assert [r.ref for r in store.vector_rows(dim=2)] == ["a.md"]
    assert [r.ref for r in store.vector_rows(dim=4)] == ["b.md"]
    assert len(store.vector_rows()) == 2


def test_vector_rows_empty_store(store: StateStore) -> None:
    assert store.vector_rows() == []


def test_latest_reports_returns_last_report_per_task(store: StateStore) -> None:
    """reindex uses this to seed Tier-3 with each task's final summary."""
    store.save_report(make_report("t1").model_copy(update={"summary": "old"}))
    store.save_report(make_report("t2").model_copy(update={"summary": "only"}))
    store.save_report(make_report("t1").model_copy(update={"summary": "new"}))

    reports = store.latest_reports()
    summaries = {r.task_id: r.summary for r in reports}
    assert summaries == {"t1": "new", "t2": "only"}
