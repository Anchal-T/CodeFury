"""Regression coverage for durable cancellation and finalization uncertainty."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor as CallerPool
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from local_executor_support import _git, make_request
from orchestrator.execution.execution_store import ExecutionStore
from orchestrator.execution.executor import (
    ExecutionConflictError,
    ExecutionHandle,
    ExecutionOutcomeUnknownError,
)
from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.runner import RunnerResult
from orchestrator.execution.serialization import execution_request_to_json
from orchestrator.execution.worker_service import create_app
from orchestrator.execution.worktree_manager import WorktreeManager


class _Runner:
    timeout = 10.0

    def __init__(
        self,
        *,
        blocked_prompt: str | None = None,
        started: threading.Event | None = None,
        release: threading.Event | None = None,
    ) -> None:
        self.blocked_prompt = blocked_prompt
        self.started = started
        self.release = release
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def run(self, prompt: str, cwd: Path) -> RunnerResult:
        with self._lock:
            self.calls.append(prompt)
        if prompt == self.blocked_prompt:
            assert self.started is not None and self.release is not None
            self.started.set()
            assert self.release.wait(5)
        (cwd / "runner-output.txt").write_text(prompt, encoding="utf-8")
        return RunnerResult(0, "worker ok", "", False, 0.1)


def _setup(tmp_path: Path, git_init):
    repo = tmp_path / "repo"
    repo.mkdir()
    git_init(repo)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(["add", "README.md"], cwd=repo)
    _git(["commit", "-m", "base"], cwd=repo)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    return worktrees


def _executor(
    worktrees: WorktreeManager,
    runner: _Runner,
    store: ExecutionStore,
    *,
    max_workers: int = 1,
    repo_id: str | None = None,
) -> LocalExecutor:
    return LocalExecutor(
        worktrees=worktrees,
        runner=runner,
        repo_id=repo_id or str(worktrees.repo_root.resolve()),
        worker_timeout_s=runner.timeout,
        max_workers=max_workers,
        execution_store=store,
    )


def test_failed_cancel_transition_leaves_queued_future_runnable(
    tmp_path: Path, git_init, python_bin: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    worktrees = _setup(tmp_path, git_init)
    started, release = threading.Event(), threading.Event()
    runner = _Runner(blocked_prompt="hold", started=started, release=release)
    store = ExecutionStore(tmp_path / "worker.db")
    executor = _executor(worktrees, runner, store)
    first_request = make_request(
        worktrees,
        task_id="first",
        prompt="hold",
        test_command=(python_bin, "-c", "pass"),
    )
    queued_request = make_request(
        worktrees,
        task_id="queued",
        prompt="run after cancellation failure",
        test_command=(python_bin, "-c", "pass"),
    )
    try:
        first = executor.submit(first_request)
        assert started.wait(5)
        queued = executor.submit(queued_request)
        original_mark_running = store.mark_running
        failed = False

        def fail_once(execution_id: str) -> None:
            nonlocal failed
            if execution_id == queued.execution_id and not failed:
                failed = True
                raise OSError("injected transition failure")
            original_mark_running(execution_id)

        monkeypatch.setattr(store, "mark_running", fail_once)
        with pytest.raises(OSError, match="injected transition failure"):
            executor.cancel(queued)

        assert executor.status(queued) == "queued"
        stored = store.get(queued.execution_id)
        assert stored is not None and stored.state == "queued"

        release.set()
        assert executor.wait(first).state == "succeeded"
        assert executor.wait(queued).state == "succeeded"
        assert runner.calls == ["hold", "run after cancellation failure"]
    finally:
        release.set()
        executor.shutdown()
        store.close()


def test_started_future_waiting_for_registry_lock_is_not_cancelled_or_transitioned_twice(
    tmp_path: Path, git_init, python_bin: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    worktrees = _setup(tmp_path, git_init)
    runner = _Runner()
    store = ExecutionStore(tmp_path / "worker.db")
    executor = _executor(worktrees, runner, store)
    registry = executor._registry
    worker_started, enter_lock, attempting_lock = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    transition_started, release_transition = threading.Event(), threading.Event()
    original_run = registry._run_record
    original_mark_running = store.mark_running
    transition_calls: list[str] = []

    def wait_for_registry_lock(record):
        worker_started.set()
        assert enter_lock.wait(5)
        attempting_lock.set()
        with registry._lock:
            pass
        return original_run(record)

    def pause_transition(execution_id: str) -> None:
        transition_calls.append(execution_id)
        transition_started.set()
        assert release_transition.wait(5)
        original_mark_running(execution_id)

    monkeypatch.setattr(registry, "_run_record", wait_for_registry_lock)
    monkeypatch.setattr(store, "mark_running", pause_transition)
    request = make_request(worktrees, test_command=(python_bin, "-c", "pass"))
    try:
        handle = executor.submit(request)
        assert worker_started.wait(5)
        with CallerPool(max_workers=1) as callers:
            cancellation = callers.submit(executor.cancel, handle)
            assert transition_started.wait(5)
            enter_lock.set()
            assert attempting_lock.wait(5)
            release_transition.set()
            assert cancellation.result(timeout=5) is False

        assert executor.status(handle) == "running"
        stored = store.get(handle.execution_id)
        assert stored is not None and stored.state == "running"
        assert executor.wait(handle).state == "succeeded"
        assert transition_calls == [handle.execution_id]
    finally:
        enter_lock.set()
        release_transition.set()
        executor.shutdown()
        store.close()


def test_execution_finalizer_failure_is_unknown_and_worker_http_returns_503(
    tmp_path: Path, git_init, python_bin: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    worktrees = _setup(tmp_path, git_init)
    runner = _Runner()
    store = ExecutionStore(tmp_path / "worker.db")
    executor = _executor(worktrees, runner, store, repo_id="trusted-repo")
    request = replace(
        make_request(worktrees, test_command=(python_bin, "-c", "pass")),
        repo_id="trusted-repo",
    )

    def fail_terminal_commit(_execution_id, _result, _artifact_path) -> None:
        raise OSError("injected terminal commit failure")

    monkeypatch.setattr(store, "complete", fail_terminal_commit)
    try:
        with TestClient(create_app(executor, worktrees)) as client:
            accepted = client.post(
                "/executions",
                json=execution_request_to_json(request),
                headers={"X-CodeFury-Service-ID": executor.service_id},
            )
            assert accepted.status_code == 202
            handle = ExecutionHandle(accepted.json()["execution_id"])
            with pytest.raises(ExecutionOutcomeUnknownError) as raised:
                executor.wait(handle)
            assert raised.value.handle == handle
            with pytest.raises(ExecutionOutcomeUnknownError) as status_error:
                executor.status(handle)
            assert status_error.value.handle == handle

            for response in (
                client.get(f"/executions/{handle.execution_id}"),
                client.get(f"/executions/{handle.execution_id}/result"),
                client.get(f"/executions/{handle.execution_id}/bundle"),
                client.post(f"/executions/{handle.execution_id}/cancel"),
            ):
                assert response.status_code == 503

        stored = store.get(handle.execution_id)
        assert stored is not None and stored.state == "finalizing"
    finally:
        executor.shutdown()
        store.close()


def test_execution_run_exception_is_unknown_and_keeps_workspace_reserved(
    tmp_path: Path,
    git_init,
    python_bin: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worktrees = _setup(tmp_path, git_init)
    runner = _Runner()
    store = ExecutionStore(tmp_path / "worker.db")
    executor = _executor(worktrees, runner, store, repo_id="trusted-repo")
    request = replace(
        make_request(worktrees, test_command=(python_bin, "-c", "pass")),
        repo_id="trusted-repo",
    )

    def fail_cleanup_succeeded(_execution_id: str) -> None:
        raise OSError("injected cleanup persistence failure")

    monkeypatch.setattr(
        executor._durable_lifecycle, "cleanup_succeeded", fail_cleanup_succeeded
    )
    try:
        with TestClient(create_app(executor, worktrees)) as client:
            accepted = client.post(
                "/executions",
                json=execution_request_to_json(request),
                headers={"X-CodeFury-Service-ID": executor.service_id},
            )
            assert accepted.status_code == 202
            handle = ExecutionHandle(accepted.json()["execution_id"])
            with pytest.raises(ExecutionOutcomeUnknownError) as raised:
                executor.wait(handle)
            assert raised.value.handle == handle
            assert raised.value.request == request
            with pytest.raises(ExecutionOutcomeUnknownError) as status_error:
                executor.status(handle)
            assert status_error.value.handle == handle

            for response in (
                client.get(f"/executions/{handle.execution_id}"),
                client.get(f"/executions/{handle.execution_id}/result"),
                client.get(f"/executions/{handle.execution_id}/bundle"),
                client.post(f"/executions/{handle.execution_id}/cancel"),
            ):
                assert response.status_code == 503

        with pytest.raises(RuntimeError, match="not complete"):
            executor.resolve_review(request.task_id, request.attempt, retry=True)
        retry = replace(request, attempt=request.attempt + 1)
        with pytest.raises(ExecutionConflictError, match="workspace"):
            executor.submit(retry)
    finally:
        executor.shutdown()
        store.close()


def test_cancellation_finalizer_failure_is_unknown_not_future_cancelled_error(
    tmp_path: Path, git_init, python_bin: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    worktrees = _setup(tmp_path, git_init)
    started, release = threading.Event(), threading.Event()
    runner = _Runner(blocked_prompt="hold", started=started, release=release)
    store = ExecutionStore(tmp_path / "worker.db")
    executor = _executor(worktrees, runner, store)
    first_request = make_request(
        worktrees,
        task_id="first",
        prompt="hold",
        test_command=(python_bin, "-c", "pass"),
    )
    cancel_request = make_request(
        worktrees,
        task_id="cancel-me",
        prompt="never run",
        test_command=(python_bin, "-c", "pass"),
    )
    original_complete = store.complete
    finalization_started, release_finalization = threading.Event(), threading.Event()

    def fail_cancel_complete(execution_id, result, artifact_path) -> None:
        if execution_id != target.execution_id:
            original_complete(execution_id, result, artifact_path)
            return
        finalization_started.set()
        assert release_finalization.wait(5)
        raise OSError("injected cancellation terminal commit failure")

    try:
        first = executor.submit(first_request)
        assert started.wait(5)
        target = executor.submit(cancel_request)
        monkeypatch.setattr(store, "complete", fail_cancel_complete)
        with CallerPool(max_workers=2) as callers:
            cancel_future = callers.submit(executor.cancel, target)
            assert finalization_started.wait(5)
            wait_started = threading.Event()

            def wait_for_cancelled_execution():
                wait_started.set()
                return executor.wait(target)

            wait_future = callers.submit(wait_for_cancelled_execution)
            assert wait_started.wait(5)
            with pytest.raises(FutureTimeout):
                wait_future.result(timeout=0.05)
            release_finalization.set()
            with pytest.raises(ExecutionOutcomeUnknownError) as cancelled:
                cancel_future.result(timeout=5)
            with pytest.raises(ExecutionOutcomeUnknownError) as waited:
                wait_future.result(timeout=5)
        assert cancelled.value.handle == target
        assert waited.value.handle == target
        stored = store.get(target.execution_id)
        assert stored is not None and stored.state == "finalizing"

        release.set()
        assert executor.wait(first).state == "succeeded"
    finally:
        release.set()
        release_finalization.set()
        executor.shutdown()
        store.close()
