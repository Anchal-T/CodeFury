"""Restart recovery for queued, interrupted, and finalizing executions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from local_executor_support import _git, make_request
from orchestrator.execution.artifacts import ArtifactStore
from orchestrator.execution import docker_container
from orchestrator.execution.docker_container import DockerContainerManager
from orchestrator.execution.execution_store import ExecutionStore
from orchestrator.execution.execution_store_models import StoredExecution
from orchestrator.execution.executor import ExecutionHandle, ExecutionResult
from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.process_runtime import ProcessRuntime
from orchestrator.execution.runtime import RuntimeReconciliation
from orchestrator.execution.worktree_manager import WorktreeManager


class CountingRunner:
    timeout = 10.0

    def __init__(self) -> None:
        self.calls = 0

    def run(self, prompt: str, cwd: Path):
        from orchestrator.execution.runner import RunnerResult

        self.calls += 1
        (cwd / "resumed.txt").write_text("resumed\n", encoding="utf-8")
        return RunnerResult(0, "worker ok", "", False, 0.1)


def _repo(tmp_path: Path, git_init) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    git_init(repo)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(["add", "README.md"], cwd=repo)
    _git(["commit", "-m", "base"], cwd=repo)
    return repo


def _insert_queued(
    store: ExecutionStore, request, worktrees: WorktreeManager, execution_id: str
) -> None:
    store.bind_repository(request.repo_id, worktrees.repo_root)
    branch = worktrees.branch_name(request.task_id).casefold()
    path = str(worktrees.worktree_path(request.task_id).resolve()).casefold()
    store.insert_submission(
        request,
        execution_id=execution_id,
        workspace_key=f"{branch}::{path}",
        workspace_exists=False,
    )


def _result(execution_id: str) -> ExecutionResult:
    return ExecutionResult(
        execution_id=execution_id,
        state="succeeded",
        worker_exit_code=0,
        test_exit_code=0,
        worker_timed_out=False,
        test_timed_out=False,
        worker_duration_s=0.1,
        tests_passed=True,
        blocked_marker=False,
        stdout="durable stdout",
        stderr="",
        test_output="durable tests",
        diff_ref=None,
        commit_sha=None,
    )


def _executor(
    worktrees: WorktreeManager,
    runner: CountingRunner,
    store: ExecutionStore,
    *,
    runtime=None,
) -> LocalExecutor:
    return LocalExecutor(
        worktrees=worktrees,
        runner=runner,
        repo_id=str(worktrees.repo_root.resolve()),
        worker_timeout_s=runner.timeout,
        max_workers=1,
        runtime=runtime,
        execution_store=store,
    )


def test_queued_execution_resumes_with_the_same_id(
    tmp_path: Path, git_init, python_bin: str
) -> None:
    repo = _repo(tmp_path, git_init)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    request = make_request(worktrees, test_command=(python_bin, "-c", "pass"))
    db_path = tmp_path / "worker.db"
    initial = ExecutionStore(db_path)
    _insert_queued(initial, request, worktrees, "queued-stable-id")
    initial.close()

    store = ExecutionStore(db_path)
    runner = CountingRunner()
    executor = _executor(worktrees, runner, store)
    handle = ExecutionHandle("queued-stable-id")
    try:
        result = executor.wait(handle)
        assert result.execution_id == handle.execution_id
        assert result.state == "succeeded"
        assert runner.calls == 1
    finally:
        executor.shutdown()
        store.close()


def test_interrupted_running_execution_fails_without_rerunning(
    tmp_path: Path, git_init
) -> None:
    repo = _repo(tmp_path, git_init)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    request = make_request(worktrees)
    db_path = tmp_path / "worker.db"
    initial = ExecutionStore(db_path)
    _insert_queued(initial, request, worktrees, "interrupted-id")
    initial.set_runtime_kind("interrupted-id", "process")
    initial.mark_running("interrupted-id")
    initial.close()

    store = ExecutionStore(db_path)
    runner = CountingRunner()
    executor = _executor(worktrees, runner, store)
    try:
        result = executor.wait(ExecutionHandle("interrupted-id"))
        assert result.state == "failed"
        assert (
            result.error is not None and "Infrastructure interruption" in result.error
        )
        assert runner.calls == 0
        stored = store.get("interrupted-id")
        assert stored is not None and stored.state == "failed"
    finally:
        executor.shutdown()
        store.close()


def test_process_runtime_does_not_confirm_docker_cleanup() -> None:
    from types import SimpleNamespace

    record = SimpleNamespace(
        execution_id="docker-execution",
        runtime_kind="docker",
        state="running",
        cleanup_pending=False,
        container_id=None,
        container_name=None,
    )
    reconciliation = ProcessRuntime().reconcile([record], service_id="service")

    assert reconciliation.cleaned_execution_ids == frozenset()
    assert "docker-execution" in reconciliation.cleanup_errors


def test_docker_recovery_cannot_confirm_process_or_ambiguous_cleanup(
    monkeypatch,
) -> None:
    process = type(
        "Record",
        (),
        {
            "execution_id": "process-execution",
            "runtime_kind": "process",
            "state": "running",
            "cleanup_pending": True,
            "container_id": None,
            "container_name": None,
        },
    )()
    ambiguous = type(
        "Record",
        (),
        {
            "execution_id": "legacy-execution",
            "runtime_kind": None,
            "state": "running",
            "cleanup_pending": False,
            "container_id": None,
            "container_name": None,
        },
    )()
    docker_inputs: list[object] = []

    def reconcile(_binary, records, *, service_id):
        del service_id
        docker_inputs.extend(records)
        return RuntimeReconciliation(frozenset(), {})

    monkeypatch.setattr(docker_container, "reconcile_service_containers", reconcile)
    manager = object.__new__(DockerContainerManager)
    manager.docker_binary = "docker"

    result = manager.reconcile([process, ambiguous], service_id="service")

    assert docker_inputs == [ambiguous]
    assert result.cleaned_execution_ids == frozenset()
    assert "process-execution" in result.cleanup_errors


def test_old_execution_cleanup_does_not_clear_newer_reservation(
    tmp_path: Path, git_init
) -> None:
    repo = _repo(tmp_path, git_init)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    request = make_request(worktrees)
    store = ExecutionStore(tmp_path / "worker.db")
    _insert_queued(store, request, worktrees, "old-execution")
    store.set_cleanup_pending("old-execution", True)
    with store._transaction() as conn:
        conn.execute(
            "UPDATE workspace_reservations SET active_execution_id=?, cleanup_pending=1 "
            "WHERE repo_id=? AND task_id=?",
            ("new-execution", request.repo_id, request.task_id),
        )

    store.clear_container("old-execution")

    reservation = store.reservations()[0]
    assert reservation.active_execution_id == "new-execution"
    assert reservation.cleanup_pending is True
    store.close()


def test_valid_finalizing_artifacts_are_promoted_on_restart(
    tmp_path: Path, git_init
) -> None:
    repo = _repo(tmp_path, git_init)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    request = make_request(worktrees)
    db_path = tmp_path / "worker.db"
    initial = ExecutionStore(db_path)
    _insert_queued(initial, request, worktrees, "finalizing-id")
    initial.mark_running("finalizing-id")
    result = _result("finalizing-id")
    initial.mark_finalizing("finalizing-id", result)
    artifact_path = ArtifactStore(initial.artifact_root).publish(result, None)
    initial.close()

    store = ExecutionStore(db_path)
    runner = CountingRunner()
    executor = _executor(worktrees, runner, store)
    try:
        handle = ExecutionHandle("finalizing-id")
        assert executor.status(handle) == "succeeded"
        assert executor.wait(handle) == result
        stored = store.get(handle.execution_id)
        assert stored is not None and stored.artifact_path == artifact_path
        durable = executor.durable_artifacts(handle)
        assert durable is not None
        stored_result, bundle = durable
        assert stored_result == result
        assert bundle is None
        assert runner.calls == 0
    finally:
        executor.shutdown()
        store.close()


def test_finalizing_with_invalid_bundle_is_failed_safely(
    tmp_path: Path, git_init
) -> None:
    repo = _repo(tmp_path, git_init)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    request = make_request(worktrees)
    db_path = tmp_path / "worker.db"
    initial = ExecutionStore(db_path)
    _insert_queued(initial, request, worktrees, "bad-finalizing-id")
    initial.mark_running("bad-finalizing-id")
    result = replace(
        _result("bad-finalizing-id"),
        diff_ref=worktrees.branch_name(request.task_id),
        commit_sha="f" * 40,
    )
    initial.mark_finalizing("bad-finalizing-id", result)
    ArtifactStore(initial.artifact_root).publish(result, b"not a git bundle")
    initial.close()

    store = ExecutionStore(db_path)
    runner = CountingRunner()
    executor = _executor(worktrees, runner, store)
    try:
        recovered = executor.wait(ExecutionHandle("bad-finalizing-id"))
        assert recovered.state == "failed"
        assert recovered.commit_sha is None
        assert recovered.error is not None and "invalid artifacts" in recovered.error
        assert runner.calls == 0
    finally:
        executor.shutdown()
        store.close()


def test_failed_container_cleanup_keeps_review_reservation_locked(
    tmp_path: Path, git_init
) -> None:
    repo = _repo(tmp_path, git_init)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    request = make_request(worktrees)
    store = ExecutionStore(tmp_path / "worker.db")
    _insert_queued(store, request, worktrees, "cleanup-pending-id")
    store.mark_running("cleanup-pending-id")
    store.set_container("cleanup-pending-id", "container-id", "container-name")

    class CleanupFailureRuntime(ProcessRuntime):
        def reconcile(
            self, executions: Sequence[object], *, service_id: str
        ) -> RuntimeReconciliation:
            del service_id
            record = executions[0]
            assert isinstance(record, StoredExecution)
            execution_id = record.execution_id
            return RuntimeReconciliation(
                frozenset(), {execution_id: "Docker unavailable"}
            )

    runner = CountingRunner()
    executor = _executor(worktrees, runner, store, runtime=CleanupFailureRuntime())
    try:
        result = executor.wait(ExecutionHandle("cleanup-pending-id"))
        assert result.state == "failed"
        stored = store.get("cleanup-pending-id")
        assert stored is not None and stored.cleanup_pending is True
        assert stored.container_id == "container-id"
        assert stored.container_name == "container-name"
        with pytest.raises(RuntimeError, match="cleanup is still pending"):
            executor.resolve_review(request.task_id, request.attempt, retry=True)
        assert runner.calls == 0
    finally:
        executor.shutdown()
        store.close()
