"""Separate OS processes for the restart drill: real coordinator, deterministic worker."""

from __future__ import annotations

import asyncio
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path

CAP = 3
WIDTH = 6
COUNT = 50


def worker(root: Path) -> None:
    task_id = Path.cwd().name.removeprefix("worker_")
    with closing(sqlite3.connect(root / "starts.db", isolation_level=None)) as db:
        db.execute("INSERT INTO trace VALUES (?, 1)", (task_id,))
        while not (root / "release").exists():
            time.sleep(0.05)
        Path(f"{task_id}.txt").write_text(task_id, encoding="utf-8")
        db.execute("INSERT INTO trace VALUES (?, -1)", (task_id,))


def coordinate(root: Path, schema: str, url: str) -> None:
    from dispatch_dispatcher_support import DSN, _schema_dsn

    from orchestrator.config_models import WorkerNodeConfig
    from orchestrator.contracts import Task
    from orchestrator.execution.distributed_executor import DistributedExecutor
    from orchestrator.execution.postgres_assignment_store import PostgresAssignmentStore
    from orchestrator.execution.postgres_dispatch_outbox import PostgresDispatchOutbox
    from orchestrator.execution.worktree_manager import WorktreeManager
    from orchestrator.governance.retry_policy import RetryPolicy
    from orchestrator.graph.build_graph import build_graph
    from orchestrator.graph.decompose import StaticDecomposer
    from orchestrator.memory.postgres_store import PostgresStateStore

    repo = root / "repo"
    trees = WorktreeManager(repo, root / "workspaces")
    parent = Task(
        id="batch",
        parent_id=None,
        level=1,
        goal="write files",
        deliverable="one file per task",
        status="pending",
    )
    with (
        PostgresStateStore(_schema_dsn(schema)) as state,
        PostgresAssignmentStore(DSN, schema=schema) as assignments,
    ):
        assignments.enable_admission(CAP, CAP)
        with DistributedExecutor(
            nodes=(WorkerNodeConfig("node", url),),
            worktrees=trees,
            repo_id=str(repo.resolve()),
            runtime="process",
            assignment_db=root / "assignments.db",
            assignment_store=assignments,
            dispatch_outbox=PostgresDispatchOutbox(assignments),
            worker_timeout_s=120,
            poll_interval_s=0.05,
            dispatch_recovery_deadline_s=15,
        ) as executor:
            graph = build_graph(
                store=state,
                worktrees=trees,
                executor=executor,
                repo_id=executor.repo_id,
                base_sha_provider=trees.head_sha,
                worker_timeout_s=120,
                decomposer=StaticDecomposer([f"write file {i}" for i in range(COUNT)]),
                retry_policy=RetryPolicy(max_worker_retries=0),
                test_command=[
                    sys.executable,
                    "-c",
                    "from pathlib import Path; assert list(Path().glob('batch-*.txt'))",
                ],
                max_workers=WIDTH,
                review_resolver=executor.resolve_review,
            )
            if state.tasks_by_parent(parent.id):
                # Only the replacement process releases the original workers.
                (root / "release").touch()
            result = asyncio.run(graph.ainvoke({"manager_task": parent.model_dump()}))
            assert len(result["merged"]) == COUNT, result["blockers"]


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(Path(sys.argv[2]))
    else:
        coordinate(Path(sys.argv[2]), sys.argv[3], sys.argv[4])
