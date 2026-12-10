"""Durability, idempotency, and review persistence for the Worker Service DB."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
from local_executor_support import _git, make_request
from orchestrator.execution.execution_store import ExecutionStore
from orchestrator.execution.executor import (
    ExecutionConflictError,
    ExecutionResult,
)
from orchestrator.execution.worktree_manager import WorktreeManager


def _repo(tmp_path: Path, git_init) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    git_init(repo)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(["add", "README.md"], cwd=repo)
    _git(["commit", "-m", "base"], cwd=repo)
    return repo


def _workspace_key(worktrees: WorktreeManager, task_id: str) -> str:
    branch = worktrees.branch_name(task_id).casefold()
    path = str(worktrees.worktree_path(task_id).resolve()).casefold()
    return f"{branch}::{path}"


def _success(execution_id: str) -> ExecutionResult:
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
        stdout="worker ok",
        stderr="",
        test_output="tests passed",
        diff_ref=None,
        commit_sha=None,
    )


def test_idempotent_hash_conflicts_and_service_id_survive_restart(
    tmp_path: Path, git_init
) -> None:
    repo = _repo(tmp_path, git_init)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    request = make_request(worktrees)
    db_path = tmp_path / "worker.db"
    workspace_key = _workspace_key(worktrees, request.task_id)

    store = ExecutionStore(db_path)
    service_id = store.service_id
    stored, allow_reuse = store.insert_submission(
        request,
        execution_id="execution-one",
        workspace_key=workspace_key,
        workspace_exists=False,
    )
    duplicate, duplicate_reuse = store.insert_submission(
        request,
        execution_id="ignored-new-id",
        workspace_key=workspace_key,
        workspace_exists=False,
    )
    assert stored.execution_id == duplicate.execution_id == "execution-one"
    assert allow_reuse is duplicate_reuse is False
    assert stored.request_hash == duplicate.request_hash

    with pytest.raises(ExecutionConflictError, match="different inputs"):
        store.insert_submission(
            replace(request, prompt="different immutable prompt"),
            execution_id="execution-two",
            workspace_key=workspace_key,
            workspace_exists=False,
        )

    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        store._conn().execute(
            "UPDATE executions SET request_hash='tampered' WHERE execution_id=?",
            (stored.execution_id,),
        )
    store.close()

    reopened = ExecutionStore(db_path)
    try:
        assert reopened.service_id == service_id
        reopened.mark_running(stored.execution_id)
        result = _success(stored.execution_id)
        reopened.mark_finalizing(stored.execution_id, result)
        reopened.complete(stored.execution_id, result, None)
        reopened.resolve_review(request.repo_id, request.task_id, 1, retry=True)
        assert reopened.review_decision(request.repo_id, request.task_id, 1) is True

        reservation = reopened.reservations()[0]
        assert reservation.active_execution_id is None
        assert reservation.authorized_attempt == 2

        retry_request = replace(request, attempt=2)
        retry, allow_reuse = reopened.insert_submission(
            retry_request,
            execution_id="execution-retry",
            workspace_key=workspace_key,
            workspace_exists=True,
        )
        assert retry.execution_id == "execution-retry"
        assert allow_reuse is True
        assert reopened.reservations()[0].active_execution_id == "execution-retry"
    finally:
        reopened.close()


def test_concurrent_identical_submissions_share_one_durable_execution(
    tmp_path: Path, git_init
) -> None:
    repo = _repo(tmp_path, git_init)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    request = make_request(worktrees)
    store = ExecutionStore(tmp_path / "worker.db")
    workspace_key = _workspace_key(worktrees, request.task_id)

    def submit(index: int):
        return store.insert_submission(
            request,
            execution_id=f"candidate-{index}",
            workspace_key=workspace_key,
            workspace_exists=False,
        )[0]

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(submit, range(8)))
        assert len({result.execution_id for result in results}) == 1
        assert len(store.executions()) == 1
        assert len(store.reservations()) == 1
    finally:
        store.close()


def test_database_rejects_a_second_live_service_owner(tmp_path: Path) -> None:
    db_path = tmp_path / "worker.db"
    owner = ExecutionStore(db_path)
    try:
        with pytest.raises(RuntimeError, match="already in use"):
            ExecutionStore(db_path)
    finally:
        owner.close()
