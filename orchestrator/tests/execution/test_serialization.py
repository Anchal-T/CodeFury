"""HTTP JSON round-trips for the existing execution contract."""

import pytest
from orchestrator.execution.executor import (
    ExecutionRequest,
    ExecutionResult,
    ResourceRequest,
)
from orchestrator.execution.serialization import (
    execution_request_from_json,
    execution_request_to_json,
    execution_result_from_json,
    execution_result_to_json,
)


def test_execution_request_round_trip() -> None:
    request = ExecutionRequest(
        repo_id="repo-1",
        task_id="task-1",
        attempt=2,
        base_sha="a" * 40,
        prompt="implement feature",
        test_command=("python", "-m", "pytest", "-q"),
        worker_timeout_s=30.0,
        test_timeout_s=10.0,
        commit_message="worker(task-1): implement feature",
        resources=ResourceRequest(cpu_millicores=500, memory_bytes=1024),
    )

    payload = execution_request_to_json(request)
    assert execution_request_from_json(payload) == request

    payload["attempt"] = True
    with pytest.raises(ValueError, match="invalid execution request"):
        execution_request_from_json(payload)


def test_execution_result_round_trip() -> None:
    result = ExecutionResult(
        execution_id="execution-1",
        state="succeeded",
        worker_exit_code=0,
        test_exit_code=0,
        worker_timed_out=False,
        test_timed_out=False,
        worker_duration_s=0.5,
        tests_passed=True,
        blocked_marker=False,
        stdout="worker output",
        stderr="",
        test_output="2 passed",
        diff_ref="orchestrator/worker-task-1",
        commit_sha="b" * 40,
        changed_files=("feature.py",),
    )

    payload = execution_result_to_json(result)
    assert execution_result_from_json(payload) == result

    payload["unexpected"] = True
    with pytest.raises(ValueError, match="unexpected fields"):
        execution_result_from_json(payload)
