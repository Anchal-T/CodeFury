"""Claim lifecycle tests for the PostgreSQL dispatch outbox (ANC-10)."""

from __future__ import annotations

import pytest
from uuid import uuid4

from orchestrator.execution.dispatch_outbox import StaleDispatchClaimError
from orchestrator.execution.scheduler import NoCapacityError

from test_postgres_dispatch_outbox import (
    _expire_claim,
    _node,
    _request,
    _save_task,
    _stores,
    pg_scope,  # noqa: F401  (fixture registration)
)

def test_claim_fencing_expired_recovery_and_stale_acknowledgement(pg_scope) -> None:
    assignments, state, outbox = _stores(pg_scope)
    try:
        task_id = f"claim-{uuid4().hex}"
        _save_task(state, task_id)
        request = _request(task_id)
        event = outbox.prepare_intent(request)

        claim_a = outbox.claim_specific(event.event_id, "dispatcher-a", lease_s=60)
        assert claim_a is not None and claim_a.generation == 1
        assert outbox.claim_specific(event.event_id, "dispatcher-b", lease_s=60) is None
        assert outbox.claim_available(
            "dispatcher-b", repo_id="repo-outbox-test", limit=10, lease_s=60
        ) == []

        _expire_claim(assignments, event.event_id)
        claim_b = outbox.claim_specific(event.event_id, "dispatcher-b", lease_s=60)
        assert claim_b is not None
        assert claim_b.event.event_id == event.event_id
        assert claim_b.generation == claim_a.generation + 1

        assignment, _effective = outbox.reserve_and_bind(claim_b, [_node()], "process")
        with pytest.raises(StaleDispatchClaimError):
            outbox.acknowledge(claim_a, "remote-1")
        with pytest.raises(StaleDispatchClaimError):
            outbox.mark_unknown(claim_a, "stale", backoff_s=1)

        acked = outbox.acknowledge(claim_b, "remote-1")
        assert acked.state == "ACKNOWLEDGED"
        assert acked.acknowledged_at is not None
        stored = assignments.get_by_id(assignment.execution_id)
        assert stored is not None
        assert stored.remote_execution_id == "remote-1"
        assert stored.state == "queued"
    finally:
        assignments.close()
        state.close()


def test_claim_renewal_extends_only_current_generation(pg_scope) -> None:
    assignments, state, outbox = _stores(pg_scope)
    try:
        task_id = f"renew-{uuid4().hex}"
        _save_task(state, task_id)
        event = outbox.prepare_intent(_request(task_id))
        claim_a = outbox.claim_specific(event.event_id, "dispatcher-a", lease_s=60)
        assert claim_a is not None
        first_expiry = claim_a.event.claim_expires_at
        assert outbox.renew_claim(claim_a, 120) is True
        renewed = outbox.get_event(event.event_id)
        assert renewed is not None and first_expiry is not None
        assert renewed.claim_expires_at is not None
        assert renewed.claim_expires_at > first_expiry

        _expire_claim(assignments, event.event_id)
        claim_b = outbox.claim_specific(event.event_id, "dispatcher-b", lease_s=60)
        assert claim_b is not None
        assert outbox.renew_claim(claim_a, 60) is False
        assert outbox.renew_claim(claim_b, 60) is True
    finally:
        assignments.close()
        state.close()


def test_capacity_failure_retains_unbound_intent(pg_scope) -> None:
    assignments, state, outbox = _stores(pg_scope)
    try:
        task_id = f"capacity-{uuid4().hex}"
        _save_task(state, task_id)
        event = outbox.prepare_intent(_request(task_id))
        claim = outbox.claim_specific(event.event_id, "dispatcher-a", lease_s=60)
        assert claim is not None
        with pytest.raises(NoCapacityError):
            outbox.reserve_and_bind(
                claim, [_node(capacity=0)], "process"
            )
        retained = outbox.get_event(event.event_id)
        assert retained is not None
        assert retained.assignment_id is None
        assert assignments.get_for_request("repo-outbox-test", task_id, 1) is None
        outbox.mark_retry_wait(claim, "no capacity", backoff_s=5)
        retained = outbox.get_event(event.event_id)
        assert retained is not None and retained.state == "RETRY_WAIT"
        assert retained.delivery_attempts == 1
    finally:
        assignments.close()
        state.close()


