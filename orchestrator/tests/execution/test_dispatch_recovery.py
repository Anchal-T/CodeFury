"""Dispatch recovery fault-injection tests (ANC-10).

Lost responses, identity changes, expired claims, replay, terminal
recovery.
"""

from __future__ import annotations

import os
from uuid import uuid4

import pytest

from dispatch_dispatcher_support import (
    Harness,
    _NODES,
    _make_due,
    _request,
    _status,
    harness,  # noqa: F401  (fixture registration)
    pg_scope,  # noqa: F401  (fixture registration)
)
from orchestrator.execution.executor import ExecutionOutcomeUnknownError

DSN = os.environ.get("TEST_POSTGRES_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="TEST_POSTGRES_DSN is not configured")


def test_lost_response_recovers_same_execution_after_restart(harness: Harness) -> None:
    task_id = f"lost-{uuid4().hex}"
    harness.save_task(task_id)
    harness.state.record_dispatch_attempt(task_id, 1, "a" * 40)
    remote_a = harness.remotes["worker-a"]
    remote_a.mode = "lose_response"
    executor = harness.executor()
    with pytest.raises(ExecutionOutcomeUnknownError):
        executor.submit(_request(task_id))
    assert remote_a.physical_starts == 1
    event = harness.outbox.event_for_request(_request(task_id))
    assert event is not None and event.state == "UNKNOWN"
    assert event.assignment_id is not None
    pinned_node = event.node_id
    assert pinned_node == "worker-a"
    remote_id = remote_a.remote_id_for(task_id)

    remote_a.mode = "ok"
    _make_due(harness, task_id)
    restarted = harness.executor(dispatcher_id="coordinator-2")
    outcomes = restarted.reconcile_dispatch_outbox()
    assert [o.state for o in outcomes] == ["ACKNOWLEDGED"]
    assert remote_a.physical_starts == 1
    event = harness.outbox.event_for_request(_request(task_id))
    assert event is not None and event.state == "ACKNOWLEDGED"
    assert event.remote_execution_id == remote_id
    # A later duplicate submit returns the same handle without new work.
    handle = restarted.submit(_request(task_id))
    result = restarted.wait(handle)
    assert result.state == "succeeded"
    assert remote_a.physical_starts == 1


def test_service_identity_change_keeps_unknown_pinned(harness: Harness) -> None:
    task_id = f"identity-{uuid4().hex}"
    harness.save_task(task_id)
    remote_a = harness.remotes["worker-a"]
    remote_a.mode = "lose_response"
    executor = harness.executor()
    with pytest.raises(ExecutionOutcomeUnknownError):
        executor.submit(_request(task_id))
    assert remote_a.physical_starts == 1

    remote_a.mode = "ok"
    harness.registry.statuses = [
        _status(_NODES[0], service_id="impostor-service"),
        _status(_NODES[1]),
    ]
    _make_due(harness, task_id)
    outcomes = executor.reconcile_dispatch_outbox()
    assert [o.state for o in outcomes] == ["UNKNOWN"]
    assert harness.remotes["worker-b"].physical_starts == 0
    assert remote_a.physical_starts == 1
    event = harness.outbox.event_for_request(_request(task_id))
    assert event is not None and event.state == "UNKNOWN"
    assert "identity" in (event.last_error or "")


def test_late_conflict_after_ambiguous_delivery_stays_unknown_pinned(harness: Harness) -> None:
    task_id = f"lateconflict-{uuid4().hex}"
    harness.save_task(task_id)
    remote_a = harness.remotes["worker-a"]
    remote_a.mode = "lose_response"
    executor = harness.executor()
    with pytest.raises(ExecutionOutcomeUnknownError):
        executor.submit(_request(task_id))
    remote_a.mode = "reject_conflict"
    _make_due(harness, task_id)
    outcomes = executor.reconcile_dispatch_outbox()
    assert [o.state for o in outcomes] == ["UNKNOWN"]
    event = harness.outbox.event_for_request(_request(task_id))
    assert event is not None and event.state == "UNKNOWN"
    assert event.assignment_id is not None
    assert harness.assignments.get_for_request("repo-dispatch-test", task_id, 1) is not None
    assert harness.remotes["worker-b"].physical_starts == 0


def test_replay_with_rebuilt_prompt_recovers_stored_request(harness: Harness) -> None:
    task_id = f"replay-{uuid4().hex}"
    harness.save_task(task_id)
    executor = harness.executor()
    original = _request(task_id, prompt="original prompt with retry feedback")
    handle = executor.submit(original)
    # A restarted worker rebuilds the prompt without the old feedback; the
    # stored immutable request must win instead of conflicting or diverging.
    rebuilt = _request(task_id, prompt="rebuilt prompt without feedback")
    again = executor.submit(rebuilt)
    assert again == handle
    assert sum(r.physical_starts for r in harness.remotes.values()) == 1
    submitted_prompts = [r.submitted[0].prompt for r in harness.remotes.values() if r.submitted]
    assert submitted_prompts == ["original prompt with retry feedback"]


def test_lost_first_response_recovers_inside_submit(harness: Harness) -> None:
    task_id = f"losefirst-{uuid4().hex}"
    harness.save_task(task_id)
    harness.remotes["worker-a"].mode = "lose_first"
    harness.remotes["worker-b"].mode = "lose_first"
    executor = harness.executor()
    handle = executor.submit(_request(task_id))
    assert handle.execution_id
    assert sum(r.physical_starts for r in harness.remotes.values()) == 1
    event = harness.outbox.event_for_request(_request(task_id))
    assert event is not None and event.state == "ACKNOWLEDGED"


def test_expired_claim_recovery_by_second_coordinator(harness: Harness) -> None:
    task_id = f"expire-{uuid4().hex}"
    harness.save_task(task_id)
    event = harness.outbox.prepare_intent(_request(task_id))
    claim = harness.outbox.claim_specific(event.event_id, "dead-dispatcher", lease_s=60)
    assert claim is not None
    connection = harness.assignments.raw_connection()
    with harness.assignments.lock:
        connection.execute(
            "UPDATE dispatch_outbox SET claim_expires_at=clock_timestamp() "
            "- INTERVAL '1 second' WHERE event_id=%s",
            (event.event_id,),
        )
    executor = harness.executor(dispatcher_id="recovery-coordinator")
    outcomes = executor.reconcile_dispatch_outbox()
    assert [o.state for o in outcomes] == ["ACKNOWLEDGED"]
    recovered = harness.outbox.get_event(event.event_id)
    assert recovered is not None
    assert recovered.event_id == event.event_id
    assert recovered.claim_generation == claim.generation + 1
    assert sum(r.physical_starts for r in harness.remotes.values()) == 1


def test_terminal_execution_recovered_without_reexecution(harness: Harness) -> None:
    task_id = f"terminal-{uuid4().hex}"
    harness.save_task(task_id)
    executor = harness.executor()
    handle = executor.submit(_request(task_id))
    result = executor.wait(handle)
    assert result.state == "succeeded"
    calls = sum(r.submit_calls for r in harness.remotes.values())

    restarted = harness.executor(dispatcher_id="coordinator-2")
    handle2 = restarted.submit(_request(task_id))
    assert handle2 == handle
    again = restarted.wait(handle2)
    assert again.state == "succeeded"
    assert sum(r.submit_calls for r in harness.remotes.values()) == calls
    assert sum(r.physical_starts for r in harness.remotes.values()) == 1


def test_422_after_ambiguous_delivery_stays_unknown_pinned(harness: Harness) -> None:
    task_id = f"amb422-{uuid4().hex}"
    harness.save_task(task_id)
    for remote in harness.remotes.values():
        remote.mode = "lose_response"
    executor = harness.executor()
    with pytest.raises(ExecutionOutcomeUnknownError):
        executor.submit(_request(task_id))
    for remote in harness.remotes.values():
        remote.mode = "reject_request"
    _make_due(harness, task_id)
    outcomes = executor.reconcile_dispatch_outbox()
    assert [o.state for o in outcomes] == ["UNKNOWN"]
    event = harness.outbox.event_for_request(_request(task_id))
    assert event is not None and event.state == "UNKNOWN"
    assert harness.assignments.get_for_request(
        "repo-dispatch-test", task_id, 1
    ) is not None


