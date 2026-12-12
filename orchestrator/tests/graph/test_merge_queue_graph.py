"""End-to-end Manager checks with worker-only success and a broken merged tree."""

import asyncio
import json
import os
import subprocess
from uuid import uuid4

import pytest

from orchestrator.contracts import Task
from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.runner import RunnerResult
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.governance.retry_policy import RetryPolicy
from orchestrator.graph.build_graph import build_graph
from orchestrator.graph.decompose import StaticDecomposer
from orchestrator.memory.postgres_store import PostgresStateStore


class PairRunner:
    timeout = 30.0

    def __init__(self, conflict):
        self.conflict = conflict

    def run(self, prompt, cwd):
        goal = json.loads(prompt.split("Task (JSON):", 1)[1])["goal"]
        (cwd / ("shared" if self.conflict else goal)).write_text(goal)
        return RunnerResult(0, "ok", "", False, 0.1)


@pytest.fixture
def store():
    pytest.importorskip("psycopg")
    dsn = os.environ.get("TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("TEST_POSTGRES_DSN not configured")
    with PostgresStateStore(dsn) as state:
        state.init_schema()
        yield state


class Interrupt(Exception):
    pass


@pytest.mark.parametrize("stop_at", [None, "cleanup", "completion", "conflict"])
def test_manager_graph_rejects_only_the_broken_combination(
    store, tmp_path, git_init, python_bin, stop_at, monkeypatch
):
    repo = tmp_path / "repo"
    git_init(repo)
    subprocess.run(
        ["git", "commit", "--allow-empty", "-m", "base"], cwd=repo, check=True
    )
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    parent = Task(
        id=uuid4().hex,
        level=1,
        parent_id=None,
        goal="combine",
        deliverable="a + b",
        status="pending",
    )
    store.save_task(parent)
    command = [
        python_bin,
        "-c",
        "from pathlib import Path; assert not (Path('a').exists() and Path('b').exists())",
    ]
    conflict = stop_at == "conflict"
    released = []
    with LocalExecutor(
        worktrees=worktrees, runner=PairRunner(conflict), repo_id=str(repo)
    ) as executor:

        def release(task_id, attempt, retry):
            nonlocal stop_at
            if stop_at == "cleanup":
                stop_at = None
                raise Interrupt
            executor.resolve_review(task_id, attempt, retry)
            released.append(task_id)

        completion = store.record_completion_event

        def record(task_id, attempt, outcome):
            nonlocal stop_at
            result = completion(task_id, attempt, outcome)
            if stop_at in ("completion", "conflict") and outcome == "failed":
                stop_at = None
                raise Interrupt
            return result

        monkeypatch.setattr(store, "record_completion_event", record)

        def invoke():
            graph = build_graph(
                store=store,
                worktrees=worktrees,
                executor=executor,
                repo_id=executor.repo_id,
                base_sha_provider=worktrees.head_sha,
                worker_timeout_s=30,
                decomposer=StaticDecomposer(["a", "b"]),
                retry_policy=RetryPolicy(max_worker_retries=1),
                test_command=command,
                review_resolver=release,
            )
            return asyncio.run(graph.ainvoke({"manager_task": parent.model_dump()}))

        if stop_at:
            with pytest.raises(Interrupt):
                invoke()
        result = invoke()
    assert result["final_status"] == "failed"
    assert len(result["merged"]) == len(result["failed"]) == 1
    assert len(released) == len(set(released)) == 2
    assert all(report["tests_passed"] for report in result["reports"])
    if conflict:
        assert "files: shared" in result["blockers"][0]
    else:
        assert "integration tests failed before publication" in result["blockers"][0]
        assert (repo / "a").exists() != (repo / "b").exists()
    project = subprocess.check_output(
        ["git", "rev-parse", "codefury/project"], cwd=repo, text=True
    )
    assert worktrees.head_sha() == project.strip()
