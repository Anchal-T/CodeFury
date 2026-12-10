"""Tests for the shared factory that builds the CLI's LocalExecutor from config."""

from pathlib import Path

from orchestrator.config import (
    ConcurrencyConfig,
    Config,
    ExecutionConfig,
    PathsConfig,
    StorageConfig,
    WorkerNodeConfig,
)
from orchestrator.execution import build_executor as build_executor_module
from orchestrator.execution.build_executor import build_executor, build_local_executor
from orchestrator.execution.distributed_executor import DistributedExecutor
from orchestrator.execution.remote_executor import RemoteExecutor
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


def test_build_executor_selects_remote_from_config(tmp_path: Path, git_init) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git_init(repo)
    config = Config(
        execution=ExecutionConfig(
            executor="remote",
            remote_url="http://127.0.0.1:8765",
            worker_timeout_s=42.0,
        ),
        concurrency=ConcurrencyConfig(max_workers=2),
    )
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")

    built = build_executor(config, worktrees, repo, config_base=tmp_path)
    assert isinstance(built, RemoteExecutor)
    with built as executor:
        assert executor.repo_id == str(repo.resolve())
        assert executor.worker_timeout_s == 42.0
        assert executor.worktrees is worktrees


def test_build_executor_selects_distributed_and_resolves_assignment_db(
    tmp_path: Path, git_init
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git_init(repo)
    config_base = tmp_path / "config"
    config = Config(
        paths=PathsConfig(assignment_db=Path("./state/assignments.db")),
        execution=ExecutionConfig(
            executor="distributed",
            nodes=[WorkerNodeConfig("worker-a", "http://127.0.0.1:8765")],
            health_timeout_s=1.25,
            worker_timeout_s=42.0,
        ),
    )
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")

    built = build_executor(config, worktrees, repo, config_base=config_base)
    assert isinstance(built, DistributedExecutor)
    with built as executor:
        assert executor.repo_id == str(repo.resolve())
        assert executor.runtime == "process"
        assert (
            executor._assignments.path
            == (config_base / "state/assignments.db").resolve()
        )
        assert executor._registry.timeout_s == 1.25
        assert executor._remotes["worker-a"].worker_timeout_s == 42.0


def test_build_executor_uses_and_owns_postgres_assignment_store(
    tmp_path: Path, git_init, monkeypatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git_init(repo)
    dsn = "postgresql://db/app"
    made = []

    class FakePostgresAssignmentStore:
        def __init__(self, value: str) -> None:
            assert value == dsn
            self.closed = False
            made.append(self)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(
        build_executor_module,
        "PostgresAssignmentStore",
        FakePostgresAssignmentStore,
    )
    config = Config(
        storage=StorageConfig(backend="postgres", postgres_dsn=dsn),
        execution=ExecutionConfig(
            executor="distributed",
            nodes=[WorkerNodeConfig("worker-a", "http://127.0.0.1:8765")],
        ),
    )
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")

    built = build_executor(config, worktrees, repo)
    assert isinstance(built, DistributedExecutor)
    assert built._assignments is made[0]
    assert built._owns_assignments is True
    assert built._outbox is not None
    assert built._dispatcher is not None
    built.shutdown()
    assert made[0].closed is True
