"""Persistence and scheduling tests for coordinator worker assignments."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
from orchestrator.execution.assignment_store import AssignmentStore
from orchestrator.execution.executor import (
    ExecutionConflictError,
    ExecutionRequest,
    ExecutionResult,
    TerminalState,
)
from orchestrator.execution.node_registry import WorkerNodeStatus
from orchestrator.execution.scheduler import NoCapacityError


def _request(task_id: str = "task-1", attempt: int = 1) -> ExecutionRequest:
    return ExecutionRequest(
        repo_id="repo-1",
        task_id=task_id,
        attempt=attempt,
        base_sha="a" * 40,
        prompt="implement the task",
        test_command=("python", "-c", "pass"),
        worker_timeout_s=30,
        test_timeout_s=10,
        commit_message=f"worker({task_id}): implement the task",
    )


def _node(
    node_id: str,
    *,
    capacity: int = 4,
    active: int = 0,
    runtimes: tuple[str, ...] = ("process",),
    online: bool = True,
    service_id: str | None = None,
) -> WorkerNodeStatus:
    return WorkerNodeStatus(
        node_id=node_id,
        base_url=f"http://127.0.0.1:{8000 + ord(node_id[-1])}",
        online=online,
        service_id=service_id or (f"service-{node_id}" if online else None),
        supported_runtimes=runtimes if online else (),
        capacity_slots=capacity if online else 0,
        active_executions=active if online else 0,
    )


def _result(
    execution_id: str = "remote-execution-1",
    *,
    state: TerminalState = "succeeded",
    commit_sha: str | None = "b" * 40,
) -> ExecutionResult:
    return ExecutionResult(
        execution_id=execution_id,
        state=state,
        worker_exit_code=0 if state == "succeeded" else 1,
        test_exit_code=0,
        worker_timed_out=False,
        test_timed_out=False,
        worker_duration_s=0.25,
        tests_passed=state == "succeeded",
        blocked_marker=False,
        stdout="worker output",
        stderr="",
        test_output="tests passed",
        diff_ref="task-branch",
        commit_sha=commit_sha,
    )


def test_same_request_is_idempotent_and_different_inputs_conflict(
    tmp_path: Path,
) -> None:
    with AssignmentStore(tmp_path / "assignments.db") as store:
        request = _request()
        original = store.reserve_or_get(request, [_node("worker-a")], "process")
        duplicate = store.reserve_or_get(request, [], "unsupported")

        assert duplicate == original
        assert duplicate.execution_id == original.execution_id
        assert original.state == "reserved"

        with pytest.raises(ExecutionConflictError, match="different inputs"):
            store.reserve_or_get(
                replace(request, prompt="different request"),
                [_node("worker-a")],
                "process",
            )


def test_reopen_preserves_node_service_remote_handle_result_and_state(
    tmp_path: Path,
) -> None:
    path = tmp_path / "nested" / "assignments.db"
    worker = _node("worker-a", service_id="service-instance-17")
    request = _request()
    store = AssignmentStore(path)
    assignment = store.reserve_or_get(request, [worker], "process")
    store.bind_remote_execution_id(assignment.execution_id, "remote-42")
    result = _result(execution_id="remote-42", commit_sha="c" * 40)
    store.set_state(assignment.execution_id, "succeeded", result)
    store.close()

    with AssignmentStore(path) as reopened:
        restored = reopened.get_by_id(assignment.execution_id)
        assert restored is not None
        assert restored.node_id == "worker-a"
        assert restored.base_url == worker.base_url
        assert restored.service_id == "service-instance-17"
        assert restored.remote_execution_id == "remote-42"
        assert restored.state == "succeeded"
        assert restored.result == result
        assert reopened.get_for_request("repo-1", "task-1", 1) == restored
        assert restored.created_at and restored.updated_at and restored.completed_at


def test_concurrent_reservations_distribute_without_overbooking_three_nodes(
    tmp_path: Path,
) -> None:
    nodes = [_node(f"worker-{suffix}", capacity=3) for suffix in "abc"]
    requests = [_request(task_id=f"task-{index}") for index in range(9)]
    with (
        AssignmentStore(tmp_path / "assignments.db") as store,
        ThreadPoolExecutor(max_workers=9) as pool,
    ):
        assignments = list(
            pool.map(
                lambda request: store.reserve_or_get(request, nodes, "process"),
                requests,
            )
        )

        assert len({assignment.execution_id for assignment in assignments}) == 9
        assert store.loads_by_node() == {
            "worker-a": 3,
            "worker-b": 3,
            "worker-c": 3,
        }
        with pytest.raises(NoCapacityError):
            store.reserve_or_get(
                _request(task_id="task-over-capacity"), nodes, "process"
            )


def test_offline_full_and_runtime_mismatch_nodes_are_filtered(
    tmp_path: Path,
) -> None:
    candidates = [
        _node("worker-a", online=False),
        _node("worker-b", capacity=1, active=1),
        _node("worker-c", runtimes=("docker",)),
        _node("worker-d", runtimes=("process", "docker")),
    ]
    with AssignmentStore(tmp_path / "assignments.db") as store:
        assignment = store.reserve_or_get(_request(), candidates, "process")
        assert assignment.node_id == "worker-d"


def test_unknown_assignment_remains_counted_until_terminal_confirmation(
    tmp_path: Path,
) -> None:
    with AssignmentStore(tmp_path / "assignments.db") as store:
        assignment = store.reserve_or_get(
            _request(), [_node("worker-a", capacity=1)], "process"
        )
        store.set_state(assignment.execution_id, "unknown")

        assert store.loads_by_node() == {"worker-a": 1}
        with pytest.raises(NoCapacityError):
            store.reserve_or_get(
                _request(task_id="another-task"),
                [_node("worker-a", capacity=1)],
                "process",
            )

        store.set_state(assignment.execution_id, "failed", _result(state="failed"))
        assert store.loads_by_node() == {}


def test_release_unsubmitted_only_deletes_unsubmitted_reservations(
    tmp_path: Path,
) -> None:
    with AssignmentStore(tmp_path / "assignments.db") as store:
        reserved = store.reserve_or_get(
            _request(task_id="reserved"), [_node("worker-a")], "process"
        )
        assert store.release_unsubmitted(reserved.execution_id) is True
        assert store.get_by_id(reserved.execution_id) is None
        assert store.release_unsubmitted(reserved.execution_id) is False

        handle_bound = store.reserve_or_get(
            _request(task_id="handle-bound"), [_node("worker-a")], "process"
        )
        store.bind_remote_execution_id(handle_bound.execution_id, "remote-accepted")
        assert store.release_unsubmitted(handle_bound.execution_id) is False
        assert store.get_by_id(handle_bound.execution_id) is not None

        accepted = store.reserve_or_get(
            _request(task_id="accepted"), [_node("worker-a")], "process"
        )
        store.bind_remote_execution_id(accepted.execution_id, "remote-queued")
        store.set_state(accepted.execution_id, "queued")
        assert store.release_unsubmitted(accepted.execution_id) is False

        unknown = store.reserve_or_get(
            _request(task_id="unknown"), [_node("worker-a")], "process"
        )
        store.set_state(unknown.execution_id, "unknown")
        assert store.release_unsubmitted(unknown.execution_id) is False

        terminal = store.reserve_or_get(
            _request(task_id="terminal"), [_node("worker-a")], "process"
        )
        store.set_state(terminal.execution_id, "succeeded", _result())
        assert store.release_unsubmitted(terminal.execution_id) is False

        for assignment, expected_state in (
            (accepted, "queued"),
            (unknown, "unknown"),
            (terminal, "succeeded"),
        ):
            stored = store.get_by_id(assignment.execution_id)
            assert stored is not None and stored.state == expected_state


def test_nonterminal_state_rejects_a_result(tmp_path: Path) -> None:
    with AssignmentStore(tmp_path / "assignments.db") as store:
        assignment = store.reserve_or_get(_request(), [_node("worker-a")], "process")

        with pytest.raises(ValueError, match="only be persisted with terminal states"):
            store.set_state(assignment.execution_id, "running", _result())

        stored = store.get_by_id(assignment.execution_id)
        assert stored is not None
        assert stored.state == "reserved"
        assert stored.result is None
        store.set_state(assignment.execution_id, "running")
        running = store.get_by_id(assignment.execution_id)
        assert running is not None and running.state == "running"


def test_terminal_state_requires_a_matching_durable_result(tmp_path: Path) -> None:
    with AssignmentStore(tmp_path / "assignments.db") as store:
        assignment = store.reserve_or_get(_request(), [_node("worker-a")], "process")

        with pytest.raises(ValueError, match="requires a durable result"):
            store.set_state(assignment.execution_id, "succeeded")
        with pytest.raises(ValueError, match="must match the result state"):
            store.set_state(
                assignment.execution_id, "succeeded", _result(state="failed")
            )

        stored = store.get_by_id(assignment.execution_id)
        assert stored is not None and stored.state == "reserved"
        assert store.loads_by_node() == {"worker-a": 1}


def test_terminal_assignment_is_immutable_and_cannot_be_downgraded(
    tmp_path: Path,
) -> None:
    with AssignmentStore(tmp_path / "assignments.db") as store:
        assignment = store.reserve_or_get(_request(), [_node("worker-a")], "process")
        result = _result()
        store.set_state(assignment.execution_id, "succeeded", result)
        store.set_state(assignment.execution_id, "succeeded", result)

        with pytest.raises(ExecutionConflictError, match="result is immutable"):
            store.set_state(
                assignment.execution_id,
                "succeeded",
                replace(result, stdout="changed output"),
            )
        with pytest.raises(ExecutionConflictError, match="cannot be changed"):
            store.set_state(assignment.execution_id, "failed", _result(state="failed"))
        with pytest.raises(ExecutionConflictError, match="cannot be changed"):
            store.set_state(assignment.execution_id, "unknown")

        stored = store.get_by_id(assignment.execution_id)
        assert stored is not None
        assert stored.state == "succeeded"
        assert stored.result == result
        assert store.loads_by_node() == {}


def test_terminal_result_execution_id_must_match_remote_handle(
    tmp_path: Path,
) -> None:
    with AssignmentStore(tmp_path / "assignments.db") as store:
        bound = store.reserve_or_get(_request(), [_node("worker-a")], "process")
        store.bind_remote_execution_id(bound.execution_id, "remote-1")

        with pytest.raises(ExecutionConflictError, match="does not match bound"):
            store.set_state(
                bound.execution_id,
                "succeeded",
                _result(execution_id="remote-2"),
            )
        stored_bound = store.get_by_id(bound.execution_id)
        assert stored_bound is not None and stored_bound.state == "reserved"

        unbound = store.reserve_or_get(
            _request(task_id="task-2"), [_node("worker-a")], "process"
        )
        store.set_state(
            unbound.execution_id,
            "succeeded",
            _result(execution_id="remote-3"),
        )
        with pytest.raises(ExecutionConflictError, match="does not match remote"):
            store.bind_remote_execution_id(unbound.execution_id, "remote-4")


def test_remote_handle_binding_is_idempotent_but_immutable(tmp_path: Path) -> None:
    with AssignmentStore(tmp_path / "assignments.db") as store:
        assignment = store.reserve_or_get(_request(), [_node("worker-a")], "process")
        store.bind_remote_execution_id(assignment.execution_id, "remote-1")
        store.bind_remote_execution_id(assignment.execution_id, "remote-1")

        with pytest.raises(ExecutionConflictError, match="different remote"):
            store.bind_remote_execution_id(assignment.execution_id, "remote-2")
        stored = store.get_by_id(assignment.execution_id)
        assert stored is not None
        assert stored.remote_execution_id == "remote-1"


def test_review_authorization_is_immutable_and_carries_previous_commit_sha(
    tmp_path: Path,
) -> None:
    with AssignmentStore(tmp_path / "assignments.db") as store:
        first = store.reserve_or_get(_request(), [_node("worker-a")], "process")
        assert store.retry_context("repo-1", "task-1", 2) == (False, None)
        with pytest.raises(RuntimeError, match="not terminal"):
            store.resolve_review("repo-1", "task-1", 1, retry=True)

        previous_sha = "d" * 40
        store.set_state(
            first.execution_id, "succeeded", _result(commit_sha=previous_sha)
        )
        store.resolve_review("repo-1", "task-1", 1, retry=True)
        assert store.retry_context("repo-1", "task-1", 2) == (True, previous_sha)
        store.resolve_review("repo-1", "task-1", 1, retry=True)
        with pytest.raises(RuntimeError, match="conflicts"):
            store.resolve_review("repo-1", "task-1", 1, retry=False)

        retry = store.reserve_or_get(
            _request(attempt=2), [_node("worker-b")], "process"
        )
        assert retry.node_id == "worker-b"
        assert store.reserve_or_get(_request(attempt=2), [], "process") == retry
        with pytest.raises(ExecutionConflictError, match="not authorized"):
            store.reserve_or_get(_request(attempt=3), [_node("worker-a")], "process")


def test_review_outbox_is_durable_idempotent_and_acknowledged(
    tmp_path: Path,
) -> None:
    path = tmp_path / "assignments.db"
    store = AssignmentStore(path)
    assignment = store.reserve_or_get(_request(), [_node("worker-a")], "process")
    store.set_state(assignment.execution_id, "succeeded", _result())

    store.resolve_review("repo-1", "task-1", 1, retry=True)
    pending = store.pending_review("repo-1", "task-1", 1)
    assert pending is not None
    assert (pending.retry, pending.node_id, pending.service_id) == (
        True,
        "worker-a",
        "service-worker-a",
    )
    store.resolve_review("repo-1", "task-1", 1, retry=True)
    assert store.pending_reviews() == [pending]
    with pytest.raises(RuntimeError, match="conflicts"):
        store.resolve_review("repo-1", "task-1", 1, retry=False)
    store.close()

    with AssignmentStore(path) as reopened:
        assert reopened.pending_review("repo-1", "task-1", 1) == pending
        assert reopened.mark_review_delivered("repo-1", "task-1", 1) is True
        assert reopened.mark_review_delivered("repo-1", "task-1", 1) is False
        assert reopened.pending_reviews() == []
        # Replaying the already durable decision must not recreate a delivered item.
        reopened.resolve_review("repo-1", "task-1", 1, retry=True)
        assert reopened.pending_reviews() == []
        assert reopened.retry_context("repo-1", "task-1", 2) == (
            True,
            "b" * 40,
        )


def test_no_retry_review_blocks_next_attempt_but_keeps_terminal_sha(
    tmp_path: Path,
) -> None:
    with AssignmentStore(tmp_path / "assignments.db") as store:
        first = store.reserve_or_get(_request(), [_node("worker-a")], "process")
        previous_sha = "e" * 40
        store.set_state(
            first.execution_id,
            "failed",
            _result(state="failed", commit_sha=previous_sha),
        )
        store.resolve_review("repo-1", "task-1", 1, retry=False)

        assert store.retry_context("repo-1", "task-1", 2) == (False, previous_sha)
        with pytest.raises(ExecutionConflictError, match="not authorized"):
            store.reserve_or_get(_request(attempt=2), [_node("worker-a")], "process")


def test_no_eligible_node_raises_no_capacity_error(tmp_path: Path) -> None:
    candidates = [
        _node("worker-offline", online=False),
        _node("worker-full", capacity=1, active=1),
        _node("worker-wrong-runtime", runtimes=("docker",)),
    ]
    with (
        AssignmentStore(tmp_path / "assignments.db") as store,
        pytest.raises(NoCapacityError),
    ):
        store.reserve_or_get(_request(), candidates, "process")
