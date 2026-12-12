"""Offline, PostgreSQL and opt-in single-broker lifecycle replay tests."""

from __future__ import annotations

import json
import os
import time
from contextlib import closing
from unittest.mock import Mock
from uuid import uuid4

import pytest
from orchestrator.execution import timeline
from orchestrator.execution.executor import ExecutionRequest, ExecutionResult
from orchestrator.execution.node_registry import WorkerNodeStatus
from orchestrator.execution.postgres_assignment_store import PostgresAssignmentStore
from orchestrator.execution.postgres_dispatch_outbox import PostgresDispatchOutbox
from orchestrator.execution.timeline_store import TimelineStore, decode, task_key

DSN = os.getenv("TEST_POSTGRES_DSN")
SERVERS = os.getenv("TEST_KAFKA_BOOTSTRAP_SERVERS")
KEY = task_key("/private/repo", "task")


def test_wire_format_rejects_unknown_fields_and_mismatched_identity():
    event = {
        "version": 1,
        "event_id": "a" * 32 + ":dispatch.requested",
        "kind": "dispatch.requested",
        "occurred_at": "2026-01-01T00:00:00+00:00",
        "attempt": 1,
        "task_key": KEY,
    }
    assert decode(KEY.encode(), json.dumps(event).encode()) == event
    for changes in (
        {"prompt": "secret"},
        {"version": 2},
        {"attempt": False},
        {"kind": "attempt.failed"},
        {"task_key": "b" * 64},
        {"occurred_at": "not a date"},
    ):
        with pytest.raises(ValueError):
            decode(KEY.encode(), json.dumps(event | changes).encode())
    assert KEY != task_key("/another/repo", "task")


def test_producer_receipt_requires_broker_ack():
    store, producer = Mock(), Mock()
    store.pending.return_value = [{"task_key": KEY, "event_id": "id"}]
    producer.send.return_value.get.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        timeline.publish_batch(store, producer)
    store.published.assert_not_called()


@pytest.fixture
def database():
    if not DSN:
        pytest.skip("set TEST_POSTGRES_DSN")
    import psycopg
    from psycopg import sql
    from psycopg.rows import dict_row

    schema = "timeline_" + uuid4().hex
    with (
        psycopg.connect(DSN, autocommit=True, row_factory=dict_row) as db,
        PostgresAssignmentStore(DSN, schema=schema) as assignments,
    ):
        db.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
        try:
            yield TimelineStore(db), assignments
        finally:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def _request():
    return ExecutionRequest(
        repo_id="/private/repo",
        task_id="task",
        attempt=1,
        base_sha="a" * 40,
        prompt="secret prompt",
        test_command=("python",),
        worker_timeout_s=10,
        test_timeout_s=10,
        commit_message="secret commit",
    )


def _complete(assignments):
    outbox = PostgresDispatchOutbox(assignments)
    event = outbox.prepare_intent(_request())
    claim = outbox.claim_specific(event.event_id, "agent")
    node = WorkerNodeStatus(
        node_id="n",
        base_url="http://localhost:8000",
        online=True,
        service_id="s",
        supported_runtimes=("process",),
        capacity_slots=1,
        active_executions=0,
    )
    assignment, _ = outbox.reserve_and_bind(claim, [node], "process")
    outbox.acknowledge(claim, "remote")
    assignments.set_state(
        assignment.execution_id,
        "succeeded",
        ExecutionResult(
            execution_id="remote",
            state="succeeded",
            worker_exit_code=0,
            test_exit_code=0,
            worker_timed_out=False,
            test_timed_out=False,
            worker_duration_s=1,
            tests_passed=True,
            blocked_marker=False,
            stdout="secret output",
            stderr="",
            test_output="",
            diff_ref=None,
            commit_sha="b" * 40,
        ),
    )


def test_committed_facts_only_dedup_and_logical_order(database):
    store, assignments = database
    _complete(assignments)
    assert store.lag("g") == {"source": 3, "unpublished": 3, "unprojected": 3}
    events = store.pending()
    assert "secret" not in json.dumps(events) and "/private" not in json.dumps(events)
    for event in reversed(events):
        store.record("g", event)
        store.record("g", event)
    assert [r["kind"] for r in store.history("g", KEY)] == [
        "dispatch.requested",
        "dispatch.acknowledged",
        "attempt.succeeded",
    ]
    assert store.lag("g")["unprojected"] == 0
    assert store.lag("replay")["unprojected"] == 3
    assert len(store.pending()) == 3  # Recording is not a publisher acknowledgement.


def test_late_commit_is_not_lost_and_rejection_never_leaks_error(database):
    store, assignments = database
    outbox = PostgresDispatchOutbox(assignments)
    with assignments.raw_connection().transaction():
        event = outbox.prepare_intent(_request())
        assert store.pending() == []
    (pending,) = store.pending()
    store.published(pending["event_id"])
    assert store.pending() == []
    claim = outbox.claim_specific(event.event_id, "agent")
    outbox.mark_rejected(claim, "secret reason", error_kind="request")
    (rejected,) = store.pending()
    assert rejected["kind"] == "dispatch.rejected"
    assert "secret" not in json.dumps(rejected)
    assert store.lag("g") == {"source": 2, "unpublished": 1, "unprojected": 2}


def _receive(store, consumer, group):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if timeline.project_once(store, consumer, group):
            return
    pytest.fail("no Kafka record within 30s")


@pytest.mark.skipif(not SERVERS, reason="set TEST_KAFKA_BOOTSTRAP_SERVERS")
def test_unavailable_broker_duplicate_crash_boundaries_and_replay(database, monkeypatch):
    from kafka.admin import KafkaAdminClient, NewTopic
    from kafka.errors import KafkaError

    store, assignments = database
    group = "timeline-" + uuid4().hex
    topic = group + ".events"
    replay = group + "-replay"
    _complete(assignments)
    with closing(KafkaAdminClient(bootstrap_servers=SERVERS)) as admin:
        admin.create_topics([NewTopic(topic, num_partitions=1, replication_factor=1)])
        try:
            # Use an unavailable loopback endpoint without stopping a shared broker.
            with (
                pytest.raises(KafkaError),
                closing(timeline.make_producer("127.0.0.1:1")) as unavailable,
            ):
                timeline.publish_batch(store, unavailable, topic)
            assert store.lag(group)["unpublished"] == 3

            with closing(timeline.make_producer(SERVERS)) as producer:
                # Broker accepted the event; publisher died before its DB receipt.
                with monkeypatch.context() as patch:
                    patch.setattr(store, "published", Mock(side_effect=RuntimeError("crash")))
                    with pytest.raises(RuntimeError, match="crash"):
                        timeline.publish_batch(store, producer, topic)
                assert timeline.publish_batch(store, producer, topic) == 3
            assert store.lag(group)["unpublished"] == 0

            # Restart on each side of committing the projection, before offset ACK.
            for method, expected in (("record", 0), ("commit", 1)):
                with (
                    closing(timeline.make_consumer(SERVERS, group, topic)) as consumer,
                    monkeypatch.context() as patch,
                ):
                    target = store if method == "record" else consumer
                    patch.setattr(target, method, Mock(side_effect=RuntimeError("crash")))
                    with pytest.raises(RuntimeError, match="crash"):
                        _receive(store, consumer, group)
                assert len(store.history(group, KEY)) == expected
            for name in (group, replay):
                with closing(timeline.make_consumer(SERVERS, name, topic)) as consumer:
                    for _ in range(4):
                        _receive(store, consumer, name)
                assert len(store.history(name, KEY)) == 3
                assert store.lag(name)["unprojected"] == 0
            assert store.history(group, KEY) == store.history(replay, KEY)
        finally:
            admin.delete_topics([topic])
