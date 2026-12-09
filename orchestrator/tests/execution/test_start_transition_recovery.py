"""Safe retries and same-handle recovery for durable start transitions."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from local_executor_support import FakeRunner, _git, make_request
from orchestrator.execution.execution_store import ExecutionStore
from orchestrator.execution.executor import ExecutionOutcomeUnknownError
from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.serialization import execution_request_to_json
from orchestrator.execution.worker_service import create_app
from orchestrator.execution.worktree_manager import WorktreeManager


def _executor(tmp_path: Path, git_init, python_bin: str):
    repo = tmp_path / "repo"
    repo.mkdir()
    git_init(repo)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(["add", "README.md"], cwd=repo)
    _git(["commit", "-m", "base"], cwd=repo)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    store = ExecutionStore(tmp_path / "worker.db")
    runner = FakeRunner()
    executor = LocalExecutor(
        worktrees=worktrees,
        runner=runner,
        worker_timeout_s=runner.timeout,
        max_workers=1,
        execution_store=store,
    )
    request = make_request(worktrees, test_command=(python_bin, "-c", "pass"))
    return executor, store, runner, request


def test_transient_start_write_failure_retries_before_running(
    tmp_path: Path, git_init, python_bin: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor, store, runner, request = _executor(tmp_path, git_init, python_bin)
    original_mark_running = store.mark_running
    calls = 0

    def fail_once(execution_id: str) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("temporary SQLite write failure")
        original_mark_running(execution_id)

    monkeypatch.setattr(store, "mark_running", fail_once)
    try:
        handle = executor.submit(request)
        result = executor.wait(handle)
        assert result.execution_id == handle.execution_id
        assert result.state == "succeeded"
        assert calls == 2
        assert runner.calls == 1
        stored = store.get(handle.execution_id)
        assert stored is not None and stored.state == "succeeded"
    finally:
        executor.shutdown()
        store.close()


def test_persistent_start_failure_is_unknown_then_recovers_same_handle(
    tmp_path: Path, git_init, python_bin: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor, store, runner, request = _executor(tmp_path, git_init, python_bin)
    original_mark_running = store.mark_running
    calls = 0

    def always_fail(_execution_id: str) -> None:
        nonlocal calls
        calls += 1
        raise OSError("persistent SQLite write failure")

    monkeypatch.setattr(store, "mark_running", always_fail)
    try:
        handle = executor.submit(request)
        with pytest.raises(ExecutionOutcomeUnknownError) as failed:
            executor.wait(handle)
        assert failed.value.handle == handle
        assert calls >= 3
        assert runner.calls == 0
        stored = store.get(handle.execution_id)
        assert stored is not None and stored.state == "queued"

        with pytest.raises(ExecutionOutcomeUnknownError) as status:
            executor.status(handle)
        assert status.value.handle == handle

        monkeypatch.setattr(store, "mark_running", original_mark_running)
        result = executor.wait(handle)
        assert result.execution_id == handle.execution_id
        assert result.state == "succeeded"
        assert runner.calls == 1
    finally:
        executor.shutdown()
        store.close()


def test_worker_service_returns_503_for_persistently_queued_start_failure(
    tmp_path: Path, git_init, python_bin: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor, store, runner, request = _executor(tmp_path, git_init, python_bin)

    def always_fail(_execution_id: str) -> None:
        raise OSError("persistent SQLite write failure")

    monkeypatch.setattr(store, "mark_running", always_fail)
    try:
        with TestClient(create_app(executor, executor.worktrees)) as client:
            accepted = client.post(
                "/executions",
                json=execution_request_to_json(request),
                headers={"X-CodeFury-Service-ID": executor.service_id},
            )
            assert accepted.status_code == 202
            execution_id = accepted.json()["execution_id"]
            for _ in range(100):
                status = client.get(f"/executions/{execution_id}")
                if status.status_code == 503:
                    break
                assert status.status_code == 200
                time.sleep(0.01)
            else:
                pytest.fail("persistently queued start was not exposed as HTTP 503")
        stored = store.get(execution_id)
        assert stored is not None and stored.state == "queued"
        assert runner.calls == 0
    finally:
        executor.shutdown()
        store.close()


def test_unreadable_start_state_is_unknown_and_does_not_requeue_until_confirmed(
    tmp_path: Path, git_init, python_bin: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor, store, runner, request = _executor(tmp_path, git_init, python_bin)
    original_mark_running = store.mark_running
    original_get = store.get
    mark_calls = 0

    def fail_mark(_execution_id: str) -> None:
        nonlocal mark_calls
        mark_calls += 1
        raise OSError("SQLite write unavailable")

    def fail_get(_execution_id: str):
        raise OSError("SQLite read unavailable")

    monkeypatch.setattr(store, "mark_running", fail_mark)
    monkeypatch.setattr(store, "get", fail_get)
    try:
        handle = executor.submit(request)
        with pytest.raises(ExecutionOutcomeUnknownError) as failed:
            executor.wait(handle)
        assert failed.value.handle == handle
        record = executor._registry._by_id[handle.execution_id]
        failed_future = record.future
        assert runner.calls == 0
        assert mark_calls == 1

        with pytest.raises(ExecutionOutcomeUnknownError):
            executor.status(handle)
        assert record.future is failed_future
        assert mark_calls == 1

        monkeypatch.setattr(store, "mark_running", original_mark_running)
        monkeypatch.setattr(store, "get", original_get)
        result = executor.wait(handle)
        assert result.execution_id == handle.execution_id
        assert result.state == "succeeded"
        assert runner.calls == 1
    finally:
        executor.shutdown()
        store.close()


def test_failed_start_is_not_requeued_when_durable_row_is_running(
    tmp_path: Path, git_init, python_bin: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor, store, runner, request = _executor(tmp_path, git_init, python_bin)
    original_mark_running = store.mark_running

    def fail_mark(_execution_id: str) -> None:
        raise OSError("ambiguous start write")

    monkeypatch.setattr(store, "mark_running", fail_mark)
    try:
        handle = executor.submit(request)
        with pytest.raises(ExecutionOutcomeUnknownError):
            executor.wait(handle)
        record = executor._registry._by_id[handle.execution_id]
        failed_future = record.future
        assert runner.calls == 0

        original_mark_running(handle.execution_id)
        with pytest.raises(ExecutionOutcomeUnknownError) as status:
            executor.status(handle)
        assert status.value.handle == handle
        assert record.future is failed_future
        assert runner.calls == 0
    finally:
        executor.shutdown()
        store.close()
