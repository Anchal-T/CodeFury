"""Core dispatch delivery tests (ANC-10).

Submit through the outbox, capacity retention, definitive rejection,
changed-payload rejection, prior-review binding, repository scoping.
"""

from __future__ import annotations

import os
from dataclasses import replace
from uuid import uuid4

import pytest

from dispatch_dispatcher_support import (
    Harness,
    _NODES,
    _request,
    _status,
    harness,  # noqa: F401  (fixture registration)
    pg_scope,  # noqa: F401  (fixture registration)
)
from orchestrator.execution.scheduler import NoCapacityError
from orchestrator.execution.executor import (
    ExecutionConflictError,
    ExecutionRequestError,
    ExecutionResult,
)

DSN = os.environ.get("TEST_POSTGRES_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="TEST_POSTGRES_DSN is not configured")


def test_submit_delivers_through_outbox_once(harness: Harness) -> None:
    task_id = f"submit-{uuid4().hex}"
    harness.save_task(task_id)
    executor = harness.executor()
    handle = executor.submit(_request(task_id))
    event = harness.outbox.event_for_request(_request(task_id))
    assert event is not None and event.state == "ACKNOWLEDGED"
    assert event.remote_execution_id is not None
    assignment = harness.assignments.get_by_id(handle.execution_id)
    assert assignment is not None
    assert assignment.remote_execution_id == event.remote_execution_id
    total_starts = sum(r.physical_starts for r in harness.remotes.values())
    assert total_starts == 1
    # Replay of the same submit is recovered, not re-executed.
    again = executor.submit(_request(task_id))
    assert again == handle
    assert sum(r.physical_starts for r in harness.remotes.values()) == 1


def test_crash_before_http_then_reconcile_starts_exactly_once(harness: Harness) -> None:
    task_id = f"prehttp-{uuid4().hex}"
    harness.save_task(task_id)
    event = harness.outbox.prepare_intent(_request(task_id))
    assert event.state == "PENDING"
    assert sum(r.physical_starts for r in harness.remotes.values()) == 0
    executor = harness.executor(dispatcher_id="restarted")
    outcomes = executor.reconcile_dispatch_outbox()
    assert [o.state for o in outcomes] == ["ACKNOWLEDGED"]
    assert sum(r.physical_starts for r in harness.remotes.values()) == 1


def test_capacity_exhausted_retains_intent_without_assignment(harness: Harness) -> None:
    task_id = f"cap-{uuid4().hex}"
    harness.save_task(task_id)
    harness.registry.statuses = [_status(n, capacity=0) for n in _NODES]
    executor = harness.executor()
    with pytest.raises(NoCapacityError):
        executor.submit(_request(task_id))
    event = harness.outbox.event_for_request(_request(task_id))
    assert event is not None and event.state == "RETRY_WAIT"
    assert event.assignment_id is None
    assert harness.assignments.get_for_request("repo-dispatch-test", task_id, 1) is None
    assert sum(r.physical_starts for r in harness.remotes.values()) == 0

    harness.registry.statuses = [_status(n) for n in _NODES]
    handle = executor.submit(_request(task_id))
    assert handle.execution_id
    assert sum(r.physical_starts for r in harness.remotes.values()) == 1


def test_definitive_rejection_releases_reservation_and_never_retries(harness: Harness) -> None:
    task_id = f"reject-{uuid4().hex}"
    harness.save_task(task_id)
    for node, remote in harness.remotes.items():
        remote.mode = "reject_request"
    executor = harness.executor()
    with pytest.raises(ExecutionRequestError):
        executor.submit(_request(task_id))
    event = harness.outbox.event_for_request(_request(task_id))
    assert event is not None and event.state == "REJECTED"
    assert event.error_kind == "request"
    assert harness.assignments.get_for_request("repo-dispatch-test", task_id, 1) is None
    calls_before = sum(r.submit_calls for r in harness.remotes.values())
    assert executor.reconcile_dispatch_outbox() == []
    assert sum(r.submit_calls for r in harness.remotes.values()) == calls_before


def test_changed_payload_for_same_identity_is_rejected_without_execution(harness: Harness) -> None:
    task_id = f"changed-{uuid4().hex}"
    harness.save_task(task_id)
    executor = harness.executor()
    executor.submit(_request(task_id))
    with pytest.raises(ExecutionConflictError):
        executor.submit(replace(_request(task_id), test_command=("python", "-c", "evil")))
    assert sum(r.physical_starts for r in harness.remotes.values()) == 1


def test_rejected_event_reports_rejected_not_claimed(harness: Harness) -> None:
    task_id = f"rejectstate-{uuid4().hex}"
    harness.save_task(task_id)
    for remote in harness.remotes.values():
        remote.mode = "reject_request"
    executor = harness.executor()
    with pytest.raises(ExecutionRequestError):
        executor.submit(_request(task_id))
    event = harness.outbox.event_for_request(_request(task_id))
    assert event is not None
    calls_before = sum(r.submit_calls for r in harness.remotes.values())
    outcome = executor._dispatcher.deliver_event(event.event_id)
    assert outcome.state == "REJECTED"
    assert isinstance(outcome.error, ExecutionRequestError)
    assert sum(r.submit_calls for r in harness.remotes.values()) == calls_before


def test_reconcile_delivers_prior_review_before_retry_binding(harness: Harness) -> None:
    task_id = f"reviewbind-{uuid4().hex}"
    harness.save_task(task_id)
    first = harness.assignments.reserve_or_get(
        _request(task_id), harness.registry.probe(), "process"
    )
    harness.assignments.bind_remote_execution_id(first.execution_id, "remote-attempt-1")
    harness.assignments.set_state(
        first.execution_id,
        "succeeded",
        ExecutionResult(
            execution_id="remote-attempt-1", state="succeeded", worker_exit_code=0,
            test_exit_code=0, worker_timed_out=False, test_timed_out=False,
            worker_duration_s=0.1, tests_passed=True, blocked_marker=False,
            stdout="", stderr="", test_output="", diff_ref="branch",
            commit_sha="e" * 40,
        ),
    )
    harness.assignments.resolve_review("repo-dispatch-test", task_id, 1, retry=True)
    harness.state.record_dispatch_attempt(task_id, 2, "d" * 40)
    request2 = _request(task_id, attempt=2, base_sha="d" * 40)
    harness.outbox.prepare_intent(request2)

    executor = harness.executor(dispatcher_id="reconciler")
    outcomes = executor.reconcile_dispatch_outbox()
    assert [o.state for o in outcomes] == ["ACKNOWLEDGED"]
    pinned = harness.remotes[first.node_id]
    assert pinned.review_calls == [(task_id, 1, True, first.service_id)]
    submitted = [r for r in pinned.submitted if r.attempt == 2]
    assert submitted and submitted[0].base_sha == "e" * 40


def test_reconcile_claims_only_own_repository(harness: Harness) -> None:
    foreign_task = f"foreign-{uuid4().hex}"
    harness.save_task(foreign_task)
    foreign = replace(_request(foreign_task), repo_id="other-repo")
    event = harness.outbox.prepare_intent(foreign)
    executor = harness.executor()
    assert executor.reconcile_dispatch_outbox() == []
    retained = harness.outbox.get_event(event.event_id)
    assert retained is not None and retained.state == "PENDING"
    assert sum(r.physical_starts for r in harness.remotes.values()) == 0


def test_replayed_dispatch_does_not_consume_another_logical_attempt(harness: Harness) -> None:
    task_id = f"attempts-{uuid4().hex}"
    harness.save_task(task_id)
    executor = harness.executor()
    request = _request(task_id, attempt=1)
    first = executor.submit(request)
    second = executor.submit(request)
    executor.reconcile_dispatch_outbox()
    assert second == first
    assert harness.assignments.get_for_request("repo-dispatch-test", task_id, 2) is None
    assert sum(r.physical_starts for r in harness.remotes.values()) == 1
    assert sum(r.submit_calls for r in harness.remotes.values()) == 1
