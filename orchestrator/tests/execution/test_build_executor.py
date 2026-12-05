"""Tests for the shared factory that builds the CLI's LocalExecutor from config."""

from pathlib import Path

from orchestrator.config import Config, ConcurrencyConfig, ExecutionConfig
from orchestrator.execution.build_executor import build_local_executor
from orchestrator.execution.worktree_manager import WorktreeManager


def test_build_local_executor_wires_config_repo_and_worktrees(
    tmp_path: Path, git_init
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git_init(repo)
    config = Config(
        execution=ExecutionConfig(worker_timeout_s=42.0),
        concurrency=ConcurrencyConfig(max_workers=2),
    )
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")

    with build_local_executor(config, worktrees, repo) as executor:
        assert executor.repo_id == str(repo.resolve())
        assert executor.worker_timeout_s == 42.0
        assert executor.worktrees is worktrees
