"""Repository ownership checks for durable Worker Service databases."""

from __future__ import annotations

import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
from local_executor_support import FakeRunner, _git, make_request
from orchestrator.execution.execution_store import ExecutionStore
from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.worktree_manager import WorktreeManager


def _repo(path: Path, git_init) -> Path:
    path.mkdir()
    git_init(path)
    (path / "README.md").write_text("base\n", encoding="utf-8")
    _git(["add", "README.md"], cwd=path)
    _git(["commit", "-m", "base"], cwd=path)
    return path


def _executor(repo: Path, store: ExecutionStore, repo_id: str) -> LocalExecutor:
    return LocalExecutor(
        worktrees=WorktreeManager(repo, repo / "workspaces"),
        runner=FakeRunner(),
        repo_id=repo_id,
        execution_store=store,
    )


def test_database_rejects_different_clone_with_same_id_and_git_base(
    tmp_path: Path, git_init
) -> None:
    first = _repo(tmp_path / "first", git_init)
    second = tmp_path / "second"
    subprocess.run(
        ["git", "clone", "--quiet", str(first), str(second)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert _git(["rev-parse", "HEAD"], cwd=first) == _git(
        ["rev-parse", "HEAD"], cwd=second
    )
    first_worktrees = WorktreeManager(first, first / "workspaces")
    request = replace(make_request(first_worktrees), repo_id="shared-repo")
    store = ExecutionStore(tmp_path / "worker.db")
    store.bind_repository("shared-repo", first)
    store.insert_submission(
        request,
        execution_id="queued-execution",
        workspace_key="queued-workspace",
        workspace_exists=False,
    )
    store.close()

    store = ExecutionStore(tmp_path / "worker.db")
    try:
        with pytest.raises(RuntimeError, match="repository path mismatch"):
            _executor(second, store, "shared-repo")
        queued = store.get("queued-execution")
        assert queued is not None and queued.state == "queued"
    finally:
        store.close()


def test_database_rejects_different_repository_id(tmp_path: Path, git_init) -> None:
    repo = _repo(tmp_path / "repo", git_init)
    store = ExecutionStore(tmp_path / "worker.db")
    executor = _executor(repo, store, "repo-one")
    executor.shutdown()
    store.close()

    store = ExecutionStore(tmp_path / "worker.db")
    try:
        with pytest.raises(RuntimeError, match="repository ID mismatch"):
            _executor(repo, store, "repo-two")
    finally:
        store.close()


def test_repository_path_is_canonicalized_before_binding(
    tmp_path: Path, git_init
) -> None:
    repo = _repo(tmp_path / "repo", git_init)
    alias = repo / ".." / repo.name
    store = ExecutionStore(tmp_path / "worker.db")
    executor = _executor(repo, store, "repo-one")
    executor.shutdown()
    store.close()

    store = ExecutionStore(tmp_path / "worker.db")
    try:
        executor = _executor(alias, store, "repo-one")
        executor.shutdown()
        assert store._conn().execute(
            "SELECT value FROM service_meta WHERE key='repo_root'"
        ).fetchone()["value"] == str(repo.resolve())
    finally:
        store.close()


def test_legacy_nonempty_database_fails_closed(tmp_path: Path, git_init) -> None:
    repo = _repo(tmp_path / "repo", git_init)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    store = ExecutionStore(tmp_path / "worker.db")
    request = make_request(worktrees)
    store.insert_submission(
        request,
        execution_id="legacy-execution",
        workspace_key="legacy-workspace",
        workspace_exists=False,
    )
    store.close()

    store = ExecutionStore(tmp_path / "worker.db")
    try:
        with pytest.raises(RuntimeError, match="legacy records"):
            _executor(repo, store, request.repo_id)
    finally:
        store.close()
