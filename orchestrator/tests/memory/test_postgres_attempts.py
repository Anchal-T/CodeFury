"""Opt-in PostgreSQL integration tests for durable attempt leases."""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from orchestrator.contracts import Report, Task
from orchestrator.execution.attempt_heartbeat import AttemptLeaseLostError
from orchestrator.execution.executor import ExecutionHandle, ExecutionResult
from orchestrator.graph.worker import run_worker_task
from orchestrator.memory.postgres_store import AttemptLease, PostgresStateStore


@pytest.fixture
def postgres_dsn() -> str:
    dsn = os.environ.get("TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("TEST_POSTGRES_DSN is not configured")
    pytest.importorskip("psycopg")
    return dsn


def _task(task_id: str) -> Task:
    return Task(
        id=task_id,
        parent_id=None,
        level=0,
        goal="exercise durable attempt ownership",
        deliverable="one authoritative report",
        status="pending",
    )


def _report(task_id: str, *, agent: str, summary: str) -> Report:
    return Report(
        task_id=task_id,
        agent=agent,
        summary=summary,
        tests_passed=True,
        tokens_used=7,
    )


def _seed_task(dsn: str, task_id: str) -> None:
    store = PostgresStateStore(dsn)
    try:
        store.init_schema()
        store.save_task(_task(task_id))
    finally:
        store.close()


def _task_id() -> str:
    return f"anc9-attempt:{uuid4().hex}"


def test_active_attempt_excludes_a_second_owner(postgres_dsn: str) -> None:
    task_id = _task_id()
    _seed_task(postgres_dsn, task_id)
    store = PostgresStateStore(postgres_dsn)
    try:
        lease = store.claim_attempt(task_id, 1, "owner-a", lease_seconds=30)
        assert isinstance(lease, AttemptLease)
        assert store.claim_attempt(task_id, 2, "owner-b", lease_seconds=30) is None
        assert store.get_task(task_id).status == "in_progress"
    finally:
        store.close()


def test_heartbeat_extends_lease_and_rejects_expired_lease(
    postgres_dsn: str,
) -> None:
    task_id = _task_id()
    _seed_task(postgres_dsn, task_id)
    store = PostgresStateStore(postgres_dsn)
    try:
        initial = store.claim_attempt(task_id, 1, "owner-a", lease_seconds=0.2)
        assert initial is not None

        renewed = store.heartbeat_attempt(initial, lease_seconds=0.5)
        assert renewed is not None
        assert renewed.lease_expires_at > initial.lease_expires_at

        time.sleep(0.6)
        assert store.heartbeat_attempt(renewed, lease_seconds=1) is None
    finally:
        store.close()


def test_expired_attempt_reclaims_with_higher_token_and_fences_late_completion(
    postgres_dsn: str,
) -> None:
    task_id = _task_id()
    _seed_task(postgres_dsn, task_id)
    store = PostgresStateStore(postgres_dsn)
    try:
        old_lease = store.claim_attempt(task_id, 1, "owner-a", lease_seconds=0.1)
        assert old_lease is not None
        time.sleep(0.15)

        current_lease = store.claim_attempt(
            task_id, 2, "owner-b", lease_seconds=30
        )
        assert current_lease is not None
        assert current_lease.attempt == 2
        assert current_lease.fencing_token > old_lease.fencing_token
        assert store.heartbeat_attempt(old_lease, lease_seconds=30) is None

        stale_report = _report(
            task_id, agent="owner-a", summary="late result from expired attempt"
        )
        assert (
            store.complete_attempt(
                old_lease, stale_report, task_status="failed"
            )
            is False
        )
        assert store.authoritative_report(task_id) is None
        assert store.get_task(task_id).status == "in_progress"
    finally:
        store.close()


def test_current_lease_completion_persists_report_and_status(
    postgres_dsn: str,
) -> None:
    task_id = _task_id()
    _seed_task(postgres_dsn, task_id)
    store = PostgresStateStore(postgres_dsn)
    report = _report(task_id, agent="owner-a", summary="current attempt passed")
    try:
        lease = store.claim_attempt(task_id, 1, "owner-a", lease_seconds=30)
        assert lease is not None
        assert store.complete_attempt(lease, report, task_status="review") is True

        assert store.authoritative_report(task_id) == report
        assert store.latest_report(task_id) == report
        assert store.get_task(task_id).status == "review"
    finally:
        store.close()


def test_separate_stores_allow_exactly_one_concurrent_claim(
    postgres_dsn: str,
) -> None:
    task_id = _task_id()
    _seed_task(postgres_dsn, task_id)
    stores = [PostgresStateStore(postgres_dsn), PostgresStateStore(postgres_dsn)]
    ready = threading.Barrier(len(stores))

    def claim(index: int) -> AttemptLease | None:
        ready.wait(timeout=5)
        return stores[index].claim_attempt(
            task_id, 1, f"owner-{index}", lease_seconds=30
        )

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(claim, range(len(stores))))
        winners = [result for result in results if result is not None]
        assert len(winners) == 1
        assert winners[0].attempt == 1
        assert winners[0].task_id == task_id
    finally:
        for store in stores:
            store.close()


class _ExpireLeaseExecutor:
    """Executor stub that expires the attempt lease mid-wait."""

    def __init__(self, dsn: str, task_id: str) -> None:
        self._dsn = dsn
        self._task_id = task_id

    def submit(self, request):
        return ExecutionHandle("exec-1")

    def wait(self, handle):
        psycopg = pytest.importorskip("psycopg")
        with psycopg.connect(self._dsn, autocommit=True) as connection:
            connection.execute(
                "UPDATE task_attempts SET lease_expires_at=clock_timestamp() "
                "- INTERVAL '1 second' WHERE task_id=%s AND state='leased'",
                (self._task_id,),
            )
        time.sleep(1.2)
        return ExecutionResult(
            execution_id=handle.execution_id, state="succeeded", worker_exit_code=0,
            test_exit_code=0, worker_timed_out=False, test_timed_out=False,
            worker_duration_s=0.1, tests_passed=True, blocked_marker=False,
            stdout="", stderr="", test_output="", diff_ref="branch", commit_sha="f" * 40,
        )


def test_expired_task_lease_cannot_publish_result(postgres_dsn: str) -> None:
    """A lease lost mid-execution fences the worker pipeline's report."""
    task_id = _task_id()
    _seed_task(postgres_dsn, task_id)
    store = PostgresStateStore(postgres_dsn)
    try:
        with pytest.raises(AttemptLeaseLostError):
            run_worker_task(
                _task(task_id),
                store=store,  # type: ignore[arg-type]
                executor=_ExpireLeaseExecutor(postgres_dsn, task_id),  # type: ignore[arg-type]
                repo_id="repo-lease-test",
                base_sha_provider=lambda: "a" * 40,
                worker_timeout_s=10,
                test_command=["python", "-c", "pass"],
                attempt=1,
                attempt_lease_seconds=2,
            )
        assert store.authoritative_report(task_id) is None
        assert store.count_reports(task_id) == 0
    finally:
        store.close()
