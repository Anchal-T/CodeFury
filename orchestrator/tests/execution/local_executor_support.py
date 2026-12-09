"""Shared fakes and helpers for the LocalExecutor tests."""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path

from orchestrator.execution.executor import ExecutionRequest
from orchestrator.execution.runner import RunnerResult
from orchestrator.execution.worktree_manager import WorktreeManager


class FakeRunner:
    timeout = 10.0

    def __init__(self, action=None) -> None:
        self.action = action
        self.calls = 0
        self.lock = threading.Lock()

    def run(self, prompt: str, cwd: Path) -> RunnerResult:
        with self.lock:
            self.calls += 1
        if self.action is not None:
            return self.action(prompt, cwd)
        (cwd / "output.txt").write_text(prompt, encoding="utf-8")
        return RunnerResult(0, "worker ok", "", False, 0.1)


def _git(args: list[str], cwd: Path) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, text=True, shell=False
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def make_request(
    worktrees: WorktreeManager,
    *,
    task_id: str = "task-1",
    attempt: int = 1,
    prompt: str = "do the work",
    base_sha: str | None = None,
    test_command: tuple[str, ...] = ("python", "-c", "pass"),
    worker_timeout_s: float = 10.0,
    test_timeout_s: float = 5.0,
) -> ExecutionRequest:
    return ExecutionRequest(
        repo_id=str(worktrees.repo_root.resolve()),
        task_id=task_id,
        attempt=attempt,
        base_sha=base_sha or worktrees.head_sha(),
        prompt=prompt,
        test_command=test_command,
        worker_timeout_s=worker_timeout_s,
        test_timeout_s=test_timeout_s,
        commit_message=f"worker({task_id}): {prompt}",
    )
