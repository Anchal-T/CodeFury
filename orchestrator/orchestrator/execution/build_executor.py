"""Build the local Executor from loaded config, shared by every CLI entrypoint."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from orchestrator.execution.executor import Executor
from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.remote_executor import RemoteExecutor
from orchestrator.execution.runner import build_runner
from orchestrator.execution.runtime_factory import build_runtime
from orchestrator.execution.worktree_manager import WorktreeManager

if TYPE_CHECKING:
    from orchestrator.config import Config


def build_local_executor(
    config: Config, worktrees: WorktreeManager, repo_root: Path
) -> LocalExecutor:
    """Create the in-process executor with the configured runner and limits."""
    runner = build_runner(config.execution)
    return LocalExecutor(
        worktrees=worktrees,
        runner=runner,
        runtime=build_runtime(config.execution, runner=runner),
        repo_id=str(repo_root.resolve()),
        worker_timeout_s=config.execution.worker_timeout_s,
        max_workers=config.concurrency.max_workers,
    )


def build_executor(
    config: Config, worktrees: WorktreeManager, repo_root: Path
) -> Executor:
    """Build the configured local or HTTP execution adapter."""
    if config.execution.executor == "local":
        return build_local_executor(config, worktrees, repo_root)
    if config.execution.executor == "remote":
        return RemoteExecutor(
            base_url=config.execution.remote_url,
            worktrees=worktrees,
            repo_id=str(repo_root.resolve()),
            worker_timeout_s=config.execution.worker_timeout_s,
            request_timeout_s=config.execution.remote_request_timeout_s,
            poll_interval_s=config.execution.remote_poll_interval_s,
            connection_recovery_deadline_s=(
                config.execution.remote_recovery_deadline_s
            ),
            max_backoff_s=config.execution.remote_max_backoff_s,
        )
    raise ValueError(f"unknown execution.executor {config.execution.executor!r}")
