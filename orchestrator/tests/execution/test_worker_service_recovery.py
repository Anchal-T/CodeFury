"""Worker Service restart keeps results and reviewed bundles available."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient
from local_executor_support import _git, make_request
from orchestrator.execution.execution_store import ExecutionStore
from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.runner import RunnerResult
from orchestrator.execution.serialization import execution_request_to_json
from orchestrator.execution.worker_service import create_app
from orchestrator.execution.worktree_manager import WorktreeManager


class FileRunner:
    timeout = 10.0

    def __init__(self) -> None:
        self.calls = 0

    def run(self, prompt: str, cwd: Path) -> RunnerResult:
        self.calls += 1
        (cwd / "durable-output.txt").write_text(prompt, encoding="utf-8")
        return RunnerResult(0, "worker complete", "", False, 0.1)


def _repo(tmp_path: Path, git_init) -> Path:
    repo = tmp_path / "worker-repo"
    repo.mkdir()
    git_init(repo)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(["add", "README.md"], cwd=repo)
    _git(["commit", "-m", "base"], cwd=repo)
    return repo


def _executor(
    worktrees: WorktreeManager, runner: FileRunner, store: ExecutionStore
) -> LocalExecutor:
    return LocalExecutor(
        worktrees=worktrees,
        runner=runner,
        repo_id="trusted-repo",
        worker_timeout_s=runner.timeout,
        max_workers=1,
        execution_store=store,
    )


def test_completed_result_and_bundle_survive_service_restart(
    tmp_path: Path, git_init, python_bin: str
) -> None:
    repo = _repo(tmp_path, git_init)
    worktrees = WorktreeManager(repo, tmp_path / "worker-workspaces")
    runner = FileRunner()
    db_path = tmp_path / "worker-executions.db"
    request = replace(
        make_request(
            worktrees,
            test_command=(
                python_bin,
                "-c",
                "from pathlib import Path; assert Path('durable-output.txt').is_file()",
            ),
        ),
        repo_id="trusted-repo",
    )

    first_store = ExecutionStore(db_path)
    first_executor = _executor(worktrees, runner, first_store)
    health = {
        "status": "ok",
        "service_id": first_store.service_id,
        "supported_runtimes": ["process"],
        "capacity_slots": 1,
        "active_executions": 0,
    }
    with TestClient(create_app(first_executor, worktrees)) as client:
        assert client.get("/health").json() == health
        accepted = client.post(
            "/executions",
            json=execution_request_to_json(request),
            headers={"X-CodeFury-Service-ID": first_store.service_id},
        )
        assert accepted.status_code == 202
        execution_id = accepted.json()["execution_id"]
        for _ in range(500):
            status = client.get(f"/executions/{execution_id}").json()["state"]
            if status not in {"queued", "running"}:
                break
            time.sleep(0.01)
        else:
            raise AssertionError("Worker Service execution did not finish")
        before_result = client.get(f"/executions/{execution_id}/result")
        before_bundle = client.get(f"/executions/{execution_id}/bundle")
        assert before_result.status_code == 200
        assert before_result.json()["state"] == "succeeded"
        assert before_bundle.status_code == 200
        assert before_bundle.content.startswith(b"# v2 git bundle")
    first_executor.shutdown()
    first_store.close()

    second_store = ExecutionStore(db_path)
    second_executor = _executor(worktrees, runner, second_store)
    try:
        with TestClient(create_app(second_executor, worktrees)) as client:
            assert client.get("/health").json() == health
            after_result = client.get(f"/executions/{execution_id}/result")
            after_bundle = client.get(f"/executions/{execution_id}/bundle")
        assert after_result.status_code == 200
        assert after_result.json() == before_result.json()
        assert after_bundle.status_code == 200
        assert after_bundle.content == before_bundle.content
        assert runner.calls == 1
    finally:
        second_executor.shutdown()
        second_store.close()
