"""Build the local Executor from loaded config, shared by every CLI entrypoint."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from orchestrator.execution.distributed_executor import DistributedExecutor
from orchestrator.execution.executor import Executor
from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.postgres_assignment_store import PostgresAssignmentStore
from orchestrator.execution.postgres_dispatch_outbox import PostgresDispatchOutbox
from orchestrator.execution.remote_executor import RemoteExecutor
from orchestrator.execution.runner import build_runner
from orchestrator.execution.runtime_factory import build_runtime
from orchestrator.execution.service_auth import resolve_endpoint_token
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.memory.store_factory import require_postgres_dsn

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
    config: Config,
    worktrees: WorktreeManager,
    repo_root: Path,
    *,
    config_base: Path | None = None,
) -> Executor:
    """Build the configured local, HTTP, or distributed execution adapter."""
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
            auth_token=resolve_endpoint_token(
                config.execution.remote_url,
                auth_token_env=config.execution.remote_token_env or None,
            ),
            tls_ca_file=config.execution.remote_tls_ca_file,
        )
    if config.execution.executor == "distributed":
        assignment_db = config.paths.assignment_db
        if config_base is not None and not assignment_db.is_absolute():
            assignment_db = config_base / assignment_db
        assignment_store = None
        owns_assignment_store = None
        dispatch_outbox = None
        if config.storage.backend == "postgres":
            assignment_store = PostgresAssignmentStore(
                require_postgres_dsn(config.storage)
            )
            slots = config.concurrency
            if slots.global_slots is not None or slots.project_slots is not None:
                try:
                    if slots.global_slots is None or slots.project_slots is None:
                        raise ValueError("both shared admission limits are required")
                    assignment_store.enable_admission(slots.global_slots, slots.project_slots)
                except Exception:
                    assignment_store.close()
                    raise
            owns_assignment_store = True
            dispatch_outbox = PostgresDispatchOutbox(assignment_store)
        return DistributedExecutor(
            nodes=config.execution.nodes,
            worktrees=worktrees,
            repo_id=str(repo_root.resolve()),
            runtime=config.execution.runtime,
            assignment_db=assignment_db,
            assignment_store=assignment_store,
            owns_assignment_store=owns_assignment_store,
            dispatch_outbox=dispatch_outbox,
            dispatch_recovery_deadline_s=(
                config.execution.remote_recovery_deadline_s
            ),
            health_timeout_s=config.execution.health_timeout_s,
            worker_timeout_s=config.execution.worker_timeout_s,
            request_timeout_s=config.execution.remote_request_timeout_s,
            poll_interval_s=config.execution.remote_poll_interval_s,
            connection_recovery_deadline_s=(
                config.execution.remote_recovery_deadline_s
            ),
            max_backoff_s=config.execution.remote_max_backoff_s,
        )
    raise ValueError(f"unknown execution.executor {config.execution.executor!r}")
