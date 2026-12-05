"""Build the local Executor from loaded config, shared by every CLI entrypoint."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.runner import build_runner
from orchestrator.execution.worktree_manager import WorktreeManager

if TYPE_CHECKING:
    from orchestrator.config import Config


def build_local_executor(
    config: Config, worktrees: WorktreeManager, repo_root: Path
) -> LocalExecutor:
    """Create the in-process executor with the configured runner and limits."""
    return LocalExecutor(
        worktrees=worktrees,
        runner=build_runner(config.execution),
        repo_id=str(repo_root.resolve()),
        worker_timeout_s=config.execution.worker_timeout_s,
        max_workers=config.concurrency.max_workers,
    )
