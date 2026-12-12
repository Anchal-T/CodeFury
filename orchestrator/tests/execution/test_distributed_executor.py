"""Coordinator routing, durable recovery, and pinned-node safety tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from local_executor_support import _git
from orchestrator.config_models import WorkerNodeConfig
from orchestrator.execution.assignment_store import AssignmentStore, StoredAssignment
from orchestrator.execution.distributed_executor import DistributedExecutor
from orchestrator.execution.executor import (
    ExecutionConflictError,
    ExecutionHandle,
    ExecutionNotFoundError,
    ExecutionOutcomeUnknownError,
    ExecutionRequest,
    ExecutionRequestError,
    ExecutionResult,
    TerminalState,
)
from orchestrator.execution.node_registry import WorkerNodeStatus
from orchestrator.execution.remote_executor import RemoteExecutor
from orchestrator.execution.scheduler import NoCapacityError
from orchestrator.execution.worktree_manager import WorktreeManager

_NODE_CONFIGS = (
    WorkerNodeConfig("worker-a", "http://127.0.0.1:8101"),
    WorkerNodeConfig("worker-b", "http://127.0.0.1:8102"),
    WorkerNodeConfig("worker-c", "http://127.0.0.1:8103"),
)


def _status(
    node: WorkerNodeConfig,
    *,
    service_id: str | None = None,
    active: int = 0,
    capacity: int = 1,
    online: bool = True,
) -> WorkerNodeStatus:
    return WorkerNodeStatus(
        node_id=node.node_id,
        base_url=node.base_url,
        online=online,
        service_id=(service_id or f"service-{node.node_id}") if online else None,
        supported_runtimes=("process", "docker") if online else (),
        capacity_slots=capacity if online else 0,
        active_executions=active if online else 0,
    )


class MutableRegistry:
    def __init__(self, statuses: list[WorkerNodeStatus]) -> None:
        self.statuses = statuses
        self.probes = 0
        self.node_probes = 0

    def probe(self) -> list[WorkerNodeStatus]:
        self.probes += 1
        return list(self.statuses)

    def probe_node(self, node_id: str) -> WorkerNodeStatus:
        self.node_probes += 1
        status = next((item for item in self.statuses if item.node_id == node_id), None)
        if status is not None:
            return status
        node = next(item for item in _NODE_CONFIGS if item.node_id == node_id)
        return _status(node, online=False)

    def close(self) -> None:
        pass


class FakeRemote:
    def __init__(self, node_id: str) -> None:
        self.node_id = node_id
        self.service_id = f"service-{node_id}"
        self.calls: list[tuple] = []
        self.submitted: list[ExecutionRequest] = []
        self.expected_service_ids: list[str | None] = []
        self.expected_review_service_ids: list[str] = []
        self.review_decisions: dict[tuple[str, int], bool] = {}
        self.fail_submit: Exception | None = None
        self.fail_review: Exception | None = None
        self.fail_review_after_apply: Exception | None = None
        self.states: dict[str, str] = {}
        self.results: dict[str, ExecutionResult] = {}
        self.retry_contexts: list[
            tuple[ExecutionHandle, ExecutionRequest, bool, str | None]
        ] = []

    def submit(
        self,
        request: ExecutionRequest,
        *,
        expected_service_id: str | None = None,
    ) -> ExecutionHandle:
        self.calls.append(("submit", request.task_id, request.attempt))
        self.submitted.append(request)
        self.expected_service_ids.append(expected_service_id)
        if self.fail_submit is not None:
            error, self.fail_submit = self.fail_submit, None
            raise error
        remote_id = f"{self.node_id}-{request.task_id}-{request.attempt}"
        self.states.setdefault(remote_id, "running")
        return ExecutionHandle(remote_id)

    def status(self, handle: ExecutionHandle) -> str:
        self.calls.append(("status", handle.execution_id))
        return self.states[handle.execution_id]

    def wait(self, handle: ExecutionHandle) -> ExecutionResult:
        self.calls.append(("wait", handle.execution_id))
        result = self.results.get(handle.execution_id)
        if result is None:
            result = _result(handle.execution_id)
            self.results[handle.execution_id] = result
        self.states[handle.execution_id] = result.state
        return result

    def cancel(self, handle: ExecutionHandle) -> bool:
        self.calls.append(("cancel", handle.execution_id))
        self.states[handle.execution_id] = "cancelled"
        self.results[handle.execution_id] = _result(
            handle.execution_id, state="cancelled", commit_sha=None
        )
        return True

    def resolve_review(
        self,
        task_id: str,
        attempt: int,
        retry: bool = False,
        *,
        expected_service_id: str,
    ) -> None:
        self.calls.append(("review", task_id, attempt, retry))
        self.expected_review_service_ids.append(expected_service_id)
        if expected_service_id != self.service_id:
            raise ExecutionConflictError("Worker Service identity changed")
        if self.fail_review is not None:
            raise self.fail_review
        key = (task_id, attempt)
        previous = self.review_decisions.get(key)
        if previous is not None and previous != retry:
            raise ExecutionConflictError(
                "review decision conflicts with persisted decision"
            )
        self.review_decisions[key] = retry
        if self.fail_review_after_apply is not None:
            error, self.fail_review_after_apply = self.fail_review_after_apply, None
            raise error

    def reattach(
        self,
        handle: ExecutionHandle,
        request: ExecutionRequest,
        *,
        retry_authorized: bool = False,
        previous_sha: str | None = None,
    ) -> None:
        self.calls.append(("reattach", handle.execution_id))
        self.retry_contexts.append((handle, request, retry_authorized, previous_sha))

    def shutdown(self) -> None:
        pass


def _request(task_id: str, attempt: int = 1) -> ExecutionRequest:
    return ExecutionRequest(
        repo_id="repo-test",
        task_id=task_id,
        attempt=attempt,
        base_sha="a" * 40,
        prompt=f"implement {task_id} attempt {attempt}",
        test_command=("python", "-m", "pytest", "-q"),
        worker_timeout_s=30.0,
        test_timeout_s=10.0,
        commit_message=f"worker({task_id}): implement",
    )


def _result(
    execution_id: str,
    *,
    state: TerminalState = "succeeded",
    commit_sha: str | None = None,
) -> ExecutionResult:
    return ExecutionResult(
        execution_id=execution_id,
        state=state,
        worker_exit_code=0 if state == "succeeded" else 1,
        test_exit_code=0 if state == "succeeded" else 1,
        worker_timed_out=False,
        test_timed_out=False,
        worker_duration_s=0.1,
        tests_passed=state == "succeeded",
        blocked_marker=False,
        stdout="worker output",
        stderr="",
        test_output="tests passed" if state == "succeeded" else "tests failed",
        diff_ref="orchestrator/worker-task",
        commit_sha=commit_sha,
    )


def _stored(store: AssignmentStore, execution_id: str) -> StoredAssignment:
    assignment = store.get_by_id(execution_id)
    assert assignment is not None
    return assignment


def _executor(
    tmp_path: Path,
    *,
    statuses: list[WorkerNodeStatus] | None = None,
    remotes: dict[str, FakeRemote] | None = None,
    store: AssignmentStore | None = None,
) -> DistributedExecutor:
    return DistributedExecutor(
        nodes=_NODE_CONFIGS,
        worktrees=object(),  # type: ignore[arg-type]
        repo_id="repo-test",
        runtime="process",
        assignment_db=tmp_path / "assignments.db",
        registry=MutableRegistry(statuses or [_status(node) for node in _NODE_CONFIGS]),  # type: ignore[arg-type]
        assignment_store=store,
        remote_executors=remotes
        or {node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS},  # type: ignore[arg-type]
    )


def test_distributed_executor_rejects_duplicate_endpoints_with_injected_registry(
    tmp_path: Path,
) -> None:
    duplicate_nodes = (
        WorkerNodeConfig("worker-a", "http://localhost:8101"),
        WorkerNodeConfig("worker-b", "http://127.0.0.1:8101/"),
    )
    with pytest.raises(ValueError, match="share the same endpoint"):
        DistributedExecutor(
            nodes=duplicate_nodes,
            worktrees=object(),  # type: ignore[arg-type]
            repo_id="repo-test",
            runtime="process",
            assignment_db=tmp_path / "assignments.db",
            registry=MutableRegistry([]),  # type: ignore[arg-type]
            remote_executors={
                node.node_id: FakeRemote(node.node_id) for node in duplicate_nodes
            },  # type: ignore[arg-type]
        )


def test_reservations_distribute_and_enforce_capacity(tmp_path: Path) -> None:
    nodes = [_status(node) for node in _NODE_CONFIGS]
    remotes = {node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS}
    with AssignmentStore(tmp_path / "assignments.db") as store:
        executor = _executor(tmp_path, statuses=nodes, remotes=remotes, store=store)
        handles = [executor.submit(_request(f"task-{index}")) for index in range(3)]
        assert [_stored(store, handle.execution_id).node_id for handle in handles] == [
            "worker-a",
            "worker-b",
            "worker-c",
        ]
        assert store.loads_by_node() == {
            "worker-a": 1,
            "worker-b": 1,
            "worker-c": 1,
        }
        with pytest.raises(NoCapacityError):
            executor.submit(_request("over-capacity"))
        executor.shutdown()


def test_status_wait_cancel_and_review_remain_on_the_assigned_node(
    tmp_path: Path,
) -> None:
    remotes = {node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS}
    with AssignmentStore(tmp_path / "assignments.db") as store:
        executor = _executor(tmp_path, remotes=remotes, store=store)
        request = _request("stable-routing")
        handle = executor.submit(request)
        assignment = store.get_by_id(handle.execution_id)
        assert assignment is not None and assignment.node_id == "worker-a"

        assert executor.status(handle) == "running"
        assert executor.cancel(handle) is True
        assert store.loads_by_node() == {"worker-a": 1}
        result = executor.wait(handle)
        assert result.state == "cancelled"
        assert result.execution_id == handle.execution_id
        assert store.loads_by_node() == {}
        executor.resolve_review(request.task_id, request.attempt, retry=False)

        assert remotes["worker-a"].calls == [
            ("submit", "stable-routing", 1),
            ("status", "worker-a-stable-routing-1"),
            ("cancel", "worker-a-stable-routing-1"),
            ("reattach", "worker-a-stable-routing-1"),
            ("wait", "worker-a-stable-routing-1"),
            ("review", "stable-routing", 1, False),
        ]
        assert not remotes["worker-b"].calls
        assert not remotes["worker-c"].calls
        executor.shutdown()


def test_remote_terminal_status_does_not_free_capacity_until_wait_stores_result(
    tmp_path: Path,
) -> None:
    remotes = {node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS}
    with AssignmentStore(tmp_path / "assignments.db") as store:
        executor = _executor(tmp_path, remotes=remotes, store=store)
        handle = executor.submit(_request("terminal-status"))
        remote_id = "worker-a-terminal-status-1"
        remotes["worker-a"].states[remote_id] = "succeeded"

        assert executor.status(handle) == "succeeded"
        assignment = store.get_by_id(handle.execution_id)
        assert assignment is not None
        assert assignment.state == "queued"
        assert assignment.result is None
        assert store.loads_by_node() == {"worker-a": 1}

        result = executor.wait(handle)
        assert result.execution_id == handle.execution_id
        stored_result = _stored(store, handle.execution_id)
        assert stored_result.state == "succeeded"
        assert stored_result.result is not None
        assert stored_result.result.execution_id == "worker-a-terminal-status-1"
        assert store.loads_by_node() == {}
        executor.shutdown()


def test_lost_submission_response_recovers_exact_request_on_same_node(
    tmp_path: Path,
) -> None:
    remotes = {node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS}
    request = _request("lost-post")
    remotes["worker-a"].fail_submit = ExecutionOutcomeUnknownError(
        None, "response lost", request=request
    )
    with AssignmentStore(tmp_path / "assignments.db") as store:
        executor = _executor(tmp_path, remotes=remotes, store=store)
        with pytest.raises(ExecutionOutcomeUnknownError) as raised:
            executor.submit(request)
        assignment_id = raised.value.execution_id
        assert assignment_id is not None
        assert raised.value.handle == ExecutionHandle(assignment_id)
        assert _stored(store, assignment_id).state == "unknown"

        recovered = executor.wait(ExecutionHandle(assignment_id))
        assert recovered.execution_id == assignment_id
        assert remotes["worker-a"].submitted == [request, request]
        assert remotes["worker-b"].submitted == []
        assert remotes["worker-c"].submitted == []
        assert (
            _stored(store, assignment_id).remote_execution_id == "worker-a-lost-post-1"
        )
        executor.shutdown()


def test_unknown_assignment_never_fails_over_and_blocks_capacity(
    tmp_path: Path,
) -> None:
    registry = MutableRegistry([_status(_NODE_CONFIGS[0]), _status(_NODE_CONFIGS[1])])
    remotes = {node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS}
    request = _request("pinned-unknown")
    remotes["worker-a"].fail_submit = ExecutionOutcomeUnknownError(
        None, "lost response", request=request
    )
    with AssignmentStore(tmp_path / "assignments.db") as store:
        executor = DistributedExecutor(
            nodes=_NODE_CONFIGS[:2],
            worktrees=object(),  # type: ignore[arg-type]
            repo_id="repo-test",
            runtime="process",
            assignment_db=tmp_path / "assignments.db",
            registry=registry,  # type: ignore[arg-type]
            assignment_store=store,
            remote_executors=remotes,  # type: ignore[arg-type]
        )
        with pytest.raises(ExecutionOutcomeUnknownError) as raised:
            executor.submit(request)
        assignment_id = raised.value.execution_id
        assert assignment_id is not None
        handle = ExecutionHandle(assignment_id)
        assert store.loads_by_node() == {"worker-a": 1}

        registry.statuses = [
            _status(_NODE_CONFIGS[0], online=False),
            _status(_NODE_CONFIGS[1]),
        ]
        with pytest.raises(ExecutionOutcomeUnknownError):
            executor.wait(handle)
        assert remotes["worker-b"].submitted == []

        independent = executor.submit(_request("different-task"))
        assert _stored(store, independent.execution_id).node_id == "worker-b"
        assert store.loads_by_node() == {"worker-a": 1, "worker-b": 1}
        executor.shutdown()


def test_known_remote_handle_stays_on_pinned_worker_after_health_identity_changes(
    tmp_path: Path,
) -> None:
    registry = MutableRegistry([_status(_NODE_CONFIGS[0]), _status(_NODE_CONFIGS[1])])
    remotes = {node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS}
    with AssignmentStore(tmp_path / "assignments.db") as store:
        executor = DistributedExecutor(
            nodes=_NODE_CONFIGS[:2],
            worktrees=object(),  # type: ignore[arg-type]
            repo_id="repo-test",
            runtime="process",
            assignment_db=tmp_path / "assignments.db",
            registry=registry,  # type: ignore[arg-type]
            assignment_store=store,
            remote_executors=remotes,  # type: ignore[arg-type]
        )
        request = _request("service-changed")
        handle = executor.submit(request)
        remote_id = "worker-a-service-changed-1"
        remotes["worker-a"].results[remote_id] = _result(remote_id)
        registry.statuses = [
            _status(_NODE_CONFIGS[0], service_id="replacement-service"),
            _status(_NODE_CONFIGS[1]),
        ]

        result = executor.wait(handle)

        assert result.execution_id == handle.execution_id
        assert result.state == "succeeded"
        assert registry.node_probes == 0
        assert remotes["worker-a"].calls[-2:] == [
            ("reattach", remote_id),
            ("wait", remote_id),
        ]
        assert remotes["worker-b"].calls == []
        executor.shutdown()


def test_known_remote_handle_status_cancel_wait_bypass_unavailable_health(
    tmp_path: Path,
) -> None:
    registry = MutableRegistry([_status(node) for node in _NODE_CONFIGS])
    remotes = {node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS}
    with AssignmentStore(tmp_path / "assignments.db") as store:
        executor = DistributedExecutor(
            nodes=_NODE_CONFIGS,
            worktrees=object(),  # type: ignore[arg-type]
            repo_id="repo-test",
            runtime="process",
            assignment_db=tmp_path / "assignments.db",
            registry=registry,  # type: ignore[arg-type]
            assignment_store=store,
            remote_executors=remotes,  # type: ignore[arg-type]
        )
        handle = executor.submit(_request("health-unavailable-known-handle"))
        remote_id = "worker-a-health-unavailable-known-handle-1"
        registry.statuses = []

        assert executor.status(handle) == "running"
        assert executor.cancel(handle) is True
        result = executor.wait(handle)

        assert result.state == "cancelled"
        assert result.execution_id == handle.execution_id
        assert registry.node_probes == 0
        assert remotes["worker-a"].calls[-4:] == [
            ("status", remote_id),
            ("cancel", remote_id),
            ("reattach", remote_id),
            ("wait", remote_id),
        ]
        assert remotes["worker-b"].calls == []
        executor.shutdown()


def test_missing_handle_service_identity_mismatch_blocks_exact_resubmit(
    tmp_path: Path,
) -> None:
    registry = MutableRegistry([_status(_NODE_CONFIGS[0]), _status(_NODE_CONFIGS[1])])
    remotes = {node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS}
    request = _request("lost-handle-service-changed")
    remotes["worker-a"].fail_submit = ExecutionOutcomeUnknownError(
        None, "response lost", request=request
    )
    with AssignmentStore(tmp_path / "assignments.db") as store:
        executor = DistributedExecutor(
            nodes=_NODE_CONFIGS[:2],
            worktrees=object(),  # type: ignore[arg-type]
            repo_id="repo-test",
            runtime="process",
            assignment_db=tmp_path / "assignments.db",
            registry=registry,  # type: ignore[arg-type]
            assignment_store=store,
            remote_executors=remotes,  # type: ignore[arg-type]
        )
        with pytest.raises(ExecutionOutcomeUnknownError) as first:
            executor.submit(request)
        assignment_id = first.value.execution_id
        assert assignment_id is not None
        registry.statuses[0] = _status(
            _NODE_CONFIGS[0], service_id="replacement-service"
        )

        with pytest.raises(ExecutionOutcomeUnknownError) as recovered:
            executor.wait(ExecutionHandle(assignment_id))
        assert recovered.value.execution_id == assignment_id
        assert remotes["worker-a"].submitted == [request]
        assert remotes["worker-b"].submitted == []
        assert store.loads_by_node() == {"worker-a": 1}
        executor.shutdown()


def test_restart_reattaches_known_remote_handle_before_wait(tmp_path: Path) -> None:
    path = tmp_path / "assignments.db"
    store = AssignmentStore(path)
    first_remotes = {node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS}
    first = _executor(tmp_path, remotes=first_remotes, store=store)
    request = _request("restart-reattach")
    handle = first.submit(request)
    store.close()

    with AssignmentStore(path) as reopened:
        restarted_remotes = {
            node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS
        }
        restarted = _executor(tmp_path, remotes=restarted_remotes, store=reopened)
        result = restarted.wait(handle)
        assert result.execution_id == handle.execution_id
        assert restarted_remotes["worker-a"].calls[:2] == [
            ("reattach", "worker-a-restart-reattach-1"),
            ("wait", "worker-a-restart-reattach-1"),
        ]
        assert restarted_remotes["worker-b"].calls == []
        restarted.shutdown()
    first.shutdown()


def test_restart_reconstructs_reviewed_effective_base_from_assignment_store(
    tmp_path: Path,
) -> None:
    path = tmp_path / "assignments.db"
    store = AssignmentStore(path)
    statuses = [_status(_NODE_CONFIGS[0]), _status(_NODE_CONFIGS[1])]
    original_remotes = {
        node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS
    }
    request = _request("durable-retry-base", 1)
    previous_sha = "b" * 40
    first = DistributedExecutor(
        nodes=_NODE_CONFIGS[:2],
        worktrees=object(),  # type: ignore[arg-type]
        repo_id="repo-test",
        runtime="process",
        assignment_db=path,
        registry=MutableRegistry(statuses),  # type: ignore[arg-type]
        assignment_store=store,
        remote_executors=original_remotes,  # type: ignore[arg-type]
    )
    first_handle = first.submit(request)
    first_remote_id = "worker-a-durable-retry-base-1"
    original_remotes["worker-a"].results[first_remote_id] = _result(
        first_remote_id, state="failed", commit_sha=previous_sha
    )
    assert first.wait(first_handle).state == "failed"
    first.resolve_review(request.task_id, 1, retry=True)

    statuses[0] = _status(_NODE_CONFIGS[0], active=1, capacity=1)
    retry_request = _request(request.task_id, 2)
    effective_request = replace(retry_request, base_sha=previous_sha)
    retry_handle = first.submit(retry_request)
    retry_remote_id = "worker-b-durable-retry-base-2"
    assert original_remotes["worker-b"].submitted == [effective_request]
    assert _stored(store, retry_handle.execution_id).request == retry_request
    store.close()

    with AssignmentStore(path) as reopened:
        restarted_remotes = {
            node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS
        }
        restarted_remotes["worker-b"].results[retry_remote_id] = _result(
            retry_remote_id, commit_sha="c" * 40
        )
        restarted = DistributedExecutor(
            nodes=_NODE_CONFIGS[:2],
            worktrees=object(),  # type: ignore[arg-type]
            repo_id="repo-test",
            runtime="process",
            assignment_db=path,
            registry=MutableRegistry(statuses),  # type: ignore[arg-type]
            assignment_store=reopened,
            remote_executors=restarted_remotes,  # type: ignore[arg-type]
        )
        assert restarted.wait(retry_handle).state == "succeeded"
        assert restarted_remotes["worker-b"].retry_contexts == [
            (
                ExecutionHandle(retry_remote_id),
                effective_request,
                True,
                previous_sha,
            )
        ]
        restarted.shutdown()
    first.shutdown()


def test_cross_node_manager_retry_restores_reviewed_branch_tip(tmp_path: Path) -> None:
    statuses = [_status(_NODE_CONFIGS[0]), _status(_NODE_CONFIGS[1])]
    remotes = {node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS}
    request = _request("reviewed-retry", 1)
    previous_sha = "c" * 40
    with AssignmentStore(tmp_path / "assignments.db") as store:
        executor = DistributedExecutor(
            nodes=_NODE_CONFIGS[:2],
            worktrees=object(),  # type: ignore[arg-type]
            repo_id="repo-test",
            runtime="process",
            assignment_db=tmp_path / "assignments.db",
            registry=MutableRegistry(statuses),  # type: ignore[arg-type]
            assignment_store=store,
            remote_executors=remotes,  # type: ignore[arg-type]
        )
        first_handle = executor.submit(request)
        first_remote_id = "worker-a-reviewed-retry-1"
        remotes["worker-a"].results[first_remote_id] = _result(
            first_remote_id, state="failed", commit_sha=previous_sha
        )
        assert executor.wait(first_handle).state == "failed"
        executor.resolve_review("reviewed-retry", 1, retry=True)

        statuses[0] = _status(_NODE_CONFIGS[0], active=1, capacity=1)
        retry_request = _request("reviewed-retry", 2)
        effective_request = replace(retry_request, base_sha=previous_sha)
        assert executor.context_revision(retry_request) == previous_sha
        retry_handle = executor.submit(retry_request)
        retry_remote_id = "worker-b-reviewed-retry-2"
        remotes["worker-b"].results[retry_remote_id] = _result(
            retry_remote_id, commit_sha="d" * 40
        )
        assert executor.wait(retry_handle).state == "succeeded"

        assert _stored(store, retry_handle.execution_id).node_id == "worker-b"
        assert remotes["worker-b"].retry_contexts == [
            (
                ExecutionHandle(retry_remote_id),
                effective_request,
                True,
                previous_sha,
            )
        ]
        assert remotes["worker-b"].submitted == [effective_request]
        stored_retry = _stored(store, retry_handle.execution_id)
        assert stored_retry.request == retry_request
        assert stored_retry.request.base_sha != effective_request.base_sha
        executor.shutdown()


def test_base_bundle_sync_uses_only_the_selected_remote_executor(
    tmp_path: Path, git_init
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git_init(repo)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(["add", "README.md"], cwd=repo)
    _git(["commit", "-m", "base"], cwd=repo)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    request = replace(_request("selected-base-sync"), base_sha=worktrees.head_sha())
    seen: dict[str, list[str]] = {node.node_id: [] for node in _NODE_CONFIGS[:2]}
    service_ids: dict[str, list[str | None]] = {
        node.node_id: [] for node in _NODE_CONFIGS[:2]
    }
    base_present = {node.node_id: False for node in _NODE_CONFIGS[:2]}
    uploaded_bundles: dict[str, bytes] = {}

    def remote(node: WorkerNodeConfig) -> RemoteExecutor:
        def handle(http_request: httpx.Request) -> httpx.Response:
            seen[node.node_id].append(f"{http_request.method} {http_request.url.path}")
            service_ids[node.node_id].append(
                http_request.headers.get("X-CodeFury-Service-ID")
            )
            if http_request.method == "GET" and http_request.url.path.startswith(
                "/bases/"
            ):
                return httpx.Response(
                    200,
                    json={"present": base_present[node.node_id]},
                    request=http_request,
                )
            if http_request.method == "PUT" and http_request.url.path.startswith(
                "/bases/"
            ):
                assert http_request.headers.get("content-type") == (
                    "application/vnd.git.bundle"
                )
                uploaded_bundles[node.node_id] = http_request.read()
                base_present[node.node_id] = True
                return httpx.Response(200, request=http_request)
            if http_request.method == "POST" and http_request.url.path == "/executions":
                return httpx.Response(
                    202,
                    json={"execution_id": f"remote-{node.node_id}"},
                    request=http_request,
                )
            raise AssertionError(
                f"unexpected request: {http_request.method} {http_request.url}"
            )

        client = httpx.Client(
            base_url=node.base_url,
            transport=httpx.MockTransport(handle),
            timeout=2.0,
        )
        return RemoteExecutor(
            base_url=node.base_url,
            worktrees=worktrees,
            repo_id="repo-test",
            worker_timeout_s=30.0,
            client=client,
        )

    remotes = {node.node_id: remote(node) for node in _NODE_CONFIGS[:2]}
    registry = MutableRegistry(
        [_status(_NODE_CONFIGS[0], active=1), _status(_NODE_CONFIGS[1])]
    )
    with AssignmentStore(tmp_path / "assignments.db") as store:
        executor = DistributedExecutor(
            nodes=_NODE_CONFIGS[:2],
            worktrees=worktrees,
            repo_id="repo-test",
            runtime="process",
            assignment_db=tmp_path / "assignments.db",
            registry=registry,  # type: ignore[arg-type]
            assignment_store=store,
            remote_executors=remotes,
        )
        handle = executor.submit(request)
        assert _stored(store, handle.execution_id).node_id == "worker-b"
        assert seen["worker-a"] == []
        assert seen["worker-b"] == [
            f"GET /bases/{request.base_sha}",
            f"PUT /bases/{request.base_sha}",
            f"GET /bases/{request.base_sha}",
            "POST /executions",
        ]
        assert service_ids["worker-b"] == ["service-worker-b"] * 4
        assert base_present["worker-b"] is True
        assert uploaded_bundles["worker-b"]
        assert "worker-a" not in uploaded_bundles
        executor.shutdown()
        for client_remote in remotes.values():
            client_remote.shutdown()


def test_service_identity_change_between_health_and_post_releases_reservation(
    tmp_path: Path, git_init
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git_init(repo)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(["add", "README.md"], cwd=repo)
    _git(["commit", "-m", "base"], cwd=repo)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    request = replace(_request("service-race"), base_sha=worktrees.head_sha())
    seen: dict[str, list[str | None]] = {node.node_id: [] for node in _NODE_CONFIGS[:2]}

    def remote(node: WorkerNodeConfig) -> RemoteExecutor:
        def handle(http_request: httpx.Request) -> httpx.Response:
            if http_request.method == "GET" and http_request.url.path.startswith(
                "/bases/"
            ):
                return httpx.Response(200, json={"present": True}, request=http_request)
            if http_request.method == "POST" and http_request.url.path == "/executions":
                seen[node.node_id].append(
                    http_request.headers.get("X-CodeFury-Service-ID")
                )
                if node.node_id == "worker-a":
                    return httpx.Response(
                        409,
                        json={"detail": "Worker Service identity changed"},
                        request=http_request,
                    )
            raise AssertionError(
                f"unexpected request: {http_request.method} {http_request.url}"
            )

        client = httpx.Client(
            base_url=node.base_url,
            transport=httpx.MockTransport(handle),
            timeout=2.0,
        )
        return RemoteExecutor(
            base_url=node.base_url,
            worktrees=worktrees,
            repo_id="repo-test",
            worker_timeout_s=30.0,
            client=client,
        )

    remotes = {node.node_id: remote(node) for node in _NODE_CONFIGS[:2]}
    registry = MutableRegistry([_status(node) for node in _NODE_CONFIGS[:2]])
    with AssignmentStore(tmp_path / "assignments.db") as store:
        executor = DistributedExecutor(
            nodes=_NODE_CONFIGS[:2],
            worktrees=worktrees,
            repo_id="repo-test",
            runtime="process",
            assignment_db=tmp_path / "assignments.db",
            registry=registry,  # type: ignore[arg-type]
            assignment_store=store,
            remote_executors=remotes,
        )
        with pytest.raises(ExecutionConflictError, match="identity changed"):
            executor.submit(request)
        assert seen["worker-a"] == ["service-worker-a"]
        assert seen["worker-b"] == []
        assert store.get_for_request("repo-test", request.task_id, 1) is None
        assert store.loads_by_node() == {}
        executor.shutdown()
        for remote_executor in remotes.values():
            remote_executor.shutdown()


def test_definitive_rejection_releases_only_an_unsubmitted_reservation(
    tmp_path: Path,
) -> None:
    remotes = {node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS}
    remotes["worker-a"].fail_submit = ExecutionConflictError("workspace conflict")
    with AssignmentStore(tmp_path / "assignments.db") as store:
        executor = _executor(tmp_path, remotes=remotes, store=store)
        with pytest.raises(ExecutionConflictError, match="workspace conflict"):
            executor.submit(_request("rejected"))
        assert store.get_for_request("repo-test", "rejected", 1) is None
        assert store.loads_by_node() == {}
        executor.shutdown()


def test_existing_unknown_row_cannot_be_released_by_a_later_rejection(
    tmp_path: Path,
) -> None:
    remotes = {node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS}
    request = _request("unknown-then-reject")
    remotes["worker-a"].fail_submit = ExecutionOutcomeUnknownError(
        None, "lost response", request=request
    )
    with AssignmentStore(tmp_path / "assignments.db") as store:
        executor = _executor(tmp_path, remotes=remotes, store=store)
        with pytest.raises(ExecutionOutcomeUnknownError) as first:
            executor.submit(request)
        remotes["worker-a"].fail_submit = ExecutionRequestError("invalid request")
        with pytest.raises(ExecutionOutcomeUnknownError):
            executor.submit(request)
        assignment_id = first.value.execution_id
        assert assignment_id is not None
        assert _stored(store, assignment_id).state == "unknown"
        assert store.loads_by_node() == {"worker-a": 1}
        executor.shutdown()


def test_idempotent_existing_submit_avoids_fleet_probe(tmp_path: Path) -> None:
    registry = MutableRegistry([_status(node) for node in _NODE_CONFIGS])
    remotes = {node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS}
    with AssignmentStore(tmp_path / "assignments.db") as store:
        executor = DistributedExecutor(
            nodes=_NODE_CONFIGS,
            worktrees=object(),  # type: ignore[arg-type]
            repo_id="repo-test",
            runtime="process",
            assignment_db=tmp_path / "assignments.db",
            registry=registry,  # type: ignore[arg-type]
            assignment_store=store,
            remote_executors=remotes,  # type: ignore[arg-type]
        )
        request = _request("idempotent-probe")
        first = executor.submit(request)
        second = executor.submit(request)

        assert second == first
        assert registry.probes == 1
        assert registry.node_probes == 0
        assert remotes["worker-a"].submitted == [request]
        assert remotes["worker-a"].expected_service_ids == ["service-worker-a"]
        executor.shutdown()


def test_review_without_an_assignment_is_a_noop(tmp_path: Path) -> None:
    registry = MutableRegistry([_status(node) for node in _NODE_CONFIGS])
    remotes = {node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS}
    with AssignmentStore(tmp_path / "assignments.db") as store:
        executor = DistributedExecutor(
            nodes=_NODE_CONFIGS,
            worktrees=object(),  # type: ignore[arg-type]
            repo_id="repo-test",
            runtime="process",
            assignment_db=tmp_path / "assignments.db",
            registry=registry,  # type: ignore[arg-type]
            assignment_store=store,
            remote_executors=remotes,  # type: ignore[arg-type]
        )
        executor.resolve_review("not-submitted", 1, retry=True)
        assert registry.probes == 0
        assert registry.node_probes == 0
        assert all(not remote.calls for remote in remotes.values())
        assert store.pending_reviews() == []
        executor.shutdown()


def test_terminal_review_is_durable_even_when_assigned_worker_is_offline(
    tmp_path: Path,
) -> None:
    registry = MutableRegistry([_status(_NODE_CONFIGS[0]), _status(_NODE_CONFIGS[1])])
    remotes = {node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS}
    request = _request("offline-review")
    with AssignmentStore(tmp_path / "assignments.db") as store:
        executor = DistributedExecutor(
            nodes=_NODE_CONFIGS[:2],
            worktrees=object(),  # type: ignore[arg-type]
            repo_id="repo-test",
            runtime="process",
            assignment_db=tmp_path / "assignments.db",
            registry=registry,  # type: ignore[arg-type]
            assignment_store=store,
            remote_executors=remotes,  # type: ignore[arg-type]
        )
        handle = executor.submit(request)
        remote_id = "worker-a-offline-review-1"
        remotes["worker-a"].results[remote_id] = _result(
            remote_id, state="failed", commit_sha="e" * 40
        )
        assert executor.wait(handle).state == "failed"
        registry.statuses = [
            _status(_NODE_CONFIGS[0], online=False),
            _status(_NODE_CONFIGS[1], online=False),
        ]

        executor.resolve_review(request.task_id, 1, retry=True)

        assert store.retry_context("repo-test", request.task_id, 2) == (
            True,
            "e" * 40,
        )
        pending = store.pending_review("repo-test", request.task_id, 1)
        assert pending is not None
        assert pending.node_id == "worker-a"
        assert pending.service_id == "service-worker-a"
        assert _stored(store, handle.execution_id).state == "failed"
        assert store.loads_by_node() == {}
        assert not any(call[0] == "review" for call in remotes["worker-a"].calls)
        executor.shutdown()


def test_retry_uses_another_node_when_prior_review_delivery_is_unconfirmed(
    tmp_path: Path,
) -> None:
    registry = MutableRegistry([_status(_NODE_CONFIGS[0]), _status(_NODE_CONFIGS[1])])
    remotes = {node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS}
    request = _request("retry-after-offline-review")
    previous_sha = "f" * 40
    with AssignmentStore(tmp_path / "assignments.db") as store:
        executor = DistributedExecutor(
            nodes=_NODE_CONFIGS[:2],
            worktrees=object(),  # type: ignore[arg-type]
            repo_id="repo-test",
            runtime="process",
            assignment_db=tmp_path / "assignments.db",
            registry=registry,  # type: ignore[arg-type]
            assignment_store=store,
            remote_executors=remotes,  # type: ignore[arg-type]
        )
        first = executor.submit(request)
        first_remote_id = "worker-a-retry-after-offline-review-1"
        remotes["worker-a"].results[first_remote_id] = _result(
            first_remote_id, state="failed", commit_sha=previous_sha
        )
        assert executor.wait(first).state == "failed"
        registry.statuses[0] = _status(_NODE_CONFIGS[0], online=False)
        executor.resolve_review(request.task_id, 1, retry=True)

        retry_request = _request(request.task_id, 2)
        effective_request = replace(retry_request, base_sha=previous_sha)
        retry = executor.submit(retry_request)
        retry_remote_id = "worker-b-retry-after-offline-review-2"
        remotes["worker-b"].results[retry_remote_id] = _result(
            retry_remote_id, commit_sha="a" * 40
        )
        assert executor.wait(retry).state == "succeeded"

        assert _stored(store, retry.execution_id).node_id == "worker-b"
        assert remotes["worker-a"].submitted == [request]
        assert remotes["worker-b"].submitted == [effective_request]
        assert remotes["worker-b"].retry_contexts[0][1:] == (
            effective_request,
            True,
            previous_sha,
        )
        assert _stored(store, retry.execution_id).request == retry_request
        assert store.pending_review("repo-test", request.task_id, 1) is not None
        executor.shutdown()


def test_pending_review_is_delivered_on_later_submission_when_service_returns(
    tmp_path: Path,
) -> None:
    registry = MutableRegistry([_status(_NODE_CONFIGS[0]), _status(_NODE_CONFIGS[1])])
    remotes = {node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS}
    request = _request("review-delivery-resumes")
    with AssignmentStore(tmp_path / "assignments.db") as store:
        executor = DistributedExecutor(
            nodes=_NODE_CONFIGS[:2],
            worktrees=object(),  # type: ignore[arg-type]
            repo_id="repo-test",
            runtime="process",
            assignment_db=tmp_path / "assignments.db",
            registry=registry,  # type: ignore[arg-type]
            assignment_store=store,
            remote_executors=remotes,  # type: ignore[arg-type]
        )
        first = executor.submit(request)
        remote_id = "worker-a-review-delivery-resumes-1"
        remotes["worker-a"].results[remote_id] = _result(
            remote_id, state="failed", commit_sha="9" * 40
        )
        executor.wait(first)
        registry.statuses[0] = _status(_NODE_CONFIGS[0], online=False)
        executor.resolve_review(request.task_id, 1, retry=True)
        assert store.pending_review("repo-test", request.task_id, 1) is not None

        registry.statuses[0] = _status(_NODE_CONFIGS[0])
        retry_request = _request(request.task_id, 2)
        retry = executor.submit(retry_request)

        assert store.pending_review("repo-test", request.task_id, 1) is None
        assert _stored(store, retry.execution_id).node_id == "worker-a"
        review_index = remotes["worker-a"].calls.index(
            ("review", request.task_id, 1, True)
        )
        retry_submit_index = remotes["worker-a"].calls.index(
            ("submit", request.task_id, 2)
        )
        assert review_index < retry_submit_index
        executor.shutdown()


@pytest.mark.parametrize("delivery_failure", ["stale_identity", "missing_execution"])
def test_review_delivery_failures_leave_outbox_pending(
    tmp_path: Path, delivery_failure: str
) -> None:
    remotes = {node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS}
    with AssignmentStore(tmp_path / "assignments.db") as store:
        executor = _executor(tmp_path, remotes=remotes, store=store)
        request = _request(f"review-{delivery_failure}")
        handle = executor.submit(request)
        assignment = _stored(store, handle.execution_id)
        remote = remotes[assignment.node_id]
        assert assignment.remote_execution_id is not None
        remote.results[assignment.remote_execution_id] = _result(
            assignment.remote_execution_id,
            state="failed",
            commit_sha="e" * 40,
        )
        assert executor.wait(handle).state == "failed"

        if delivery_failure == "stale_identity":
            # Health still reports the pinned service; the service changes before
            # the POST, so only the request precondition can close this race.
            remote.service_id = "replacement-service"
        else:
            remote.fail_review = ExecutionNotFoundError("execution not found")

        executor.resolve_review(request.task_id, request.attempt, retry=True)

        assert store.pending_review("repo-test", request.task_id, 1) is not None
        assert remote.expected_review_service_ids == [assignment.service_id]
        assert remote.review_decisions == {}
        executor.shutdown()


def test_review_delivery_acknowledges_already_applied_decision_after_lost_response(
    tmp_path: Path,
) -> None:
    remotes = {node.node_id: FakeRemote(node.node_id) for node in _NODE_CONFIGS}
    with AssignmentStore(tmp_path / "assignments.db") as store:
        executor = _executor(tmp_path, remotes=remotes, store=store)
        request = _request("review-already-applied")
        handle = executor.submit(request)
        assignment = _stored(store, handle.execution_id)
        remote = remotes[assignment.node_id]
        assert assignment.remote_execution_id is not None
        remote.results[assignment.remote_execution_id] = _result(
            assignment.remote_execution_id,
            state="failed",
            commit_sha="f" * 40,
        )
        assert executor.wait(handle).state == "failed"
        remote.fail_review_after_apply = RuntimeError("review response was lost")

        executor.resolve_review(request.task_id, request.attempt, retry=True)
        assert store.pending_review("repo-test", request.task_id, 1) is not None
        assert remote.review_decisions[(request.task_id, request.attempt)] is True

        executor.resolve_review(request.task_id, request.attempt, retry=True)

        assert store.pending_review("repo-test", request.task_id, 1) is None
        assert remote.expected_review_service_ids == [
            assignment.service_id,
            assignment.service_id,
        ]
        executor.shutdown()
