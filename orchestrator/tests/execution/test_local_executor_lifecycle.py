"""Lifecycle tests for LocalExecutor: idempotency, cancellation, reservations, retries."""

from __future__ import annotations

import math
import threading
from concurrent.futures import ThreadPoolExecutor as CallerPool
from dataclasses import replace
from pathlib import Path

import pytest
from local_executor_support import FakeRunner, _git, make_request
from orchestrator.execution.executor import (
    ExecutionConflictError,
    ExecutionNotFoundError,
    ExecutionRequestError,
)
from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.runner import RunnerResult
from orchestrator.execution.worktree_manager import WorktreeManager


@pytest.fixture()
def git_repo(tmp_path: Path, git_init) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    git_init(root)
    (root / "README.md").write_text("init\n", encoding="utf-8")
    _git(["add", "-A"], cwd=root)
    _git(["commit", "-m", "init"], cwd=root)
    return root


def test_identical_submission_and_wait_are_idempotent(
    git_repo: Path, python_bin: str
) -> None:
    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    runner = FakeRunner()
    request = make_request(worktrees, test_command=(python_bin, "-c", "pass"))
    with LocalExecutor(worktrees=worktrees, runner=runner) as executor:
        first = executor.submit(request)
        duplicate = executor.submit(request)
        result = executor.wait(first)
        repeated = executor.wait(duplicate)
        assert executor.status(first) == "succeeded"
    assert first == duplicate
    assert result is repeated
    assert runner.calls == 1


def test_changed_duplicate_is_rejected_without_replacing_original(
    git_repo: Path, python_bin: str
) -> None:
    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    request = make_request(worktrees, test_command=(python_bin, "-c", "pass"))
    with LocalExecutor(worktrees=worktrees, runner=FakeRunner()) as executor:
        handle = executor.submit(request)
        with pytest.raises(ExecutionConflictError, match="different inputs"):
            executor.submit(replace(request, prompt="changed"))
        assert executor.wait(handle).state == "succeeded"


def test_simultaneous_duplicate_submissions_share_one_handle(
    git_repo: Path, python_bin: str
) -> None:
    started = threading.Event()
    release = threading.Event()

    def slow_runner(_prompt: str, cwd: Path) -> RunnerResult:
        started.set()
        assert release.wait(5)
        (cwd / "once.txt").write_text("once\n", encoding="utf-8")
        return RunnerResult(0, "", "", False, 0.1)

    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    runner = FakeRunner(slow_runner)
    request = make_request(worktrees, test_command=(python_bin, "-c", "pass"))
    with LocalExecutor(worktrees=worktrees, runner=runner) as executor:
        with CallerPool(max_workers=2) as callers:
            handles = list(callers.map(lambda _n: executor.submit(request), range(2)))
        assert started.wait(2)
        release.set()
        assert executor.wait(handles[0]).state == "succeeded"
    assert handles[0] == handles[1]
    assert runner.calls == 1


def test_queued_cancel_prevents_launch_and_running_cancel_returns_false(
    git_repo: Path, python_bin: str
) -> None:
    started = threading.Event()
    release = threading.Event()

    def blocking_runner(_prompt: str, _cwd: Path) -> RunnerResult:
        started.set()
        assert release.wait(5)
        return RunnerResult(0, "", "", False, 0.1)

    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    runner = FakeRunner(blocking_runner)
    first_request = make_request(
        worktrees, task_id="first", test_command=(python_bin, "-c", "pass")
    )
    second_request = make_request(
        worktrees, task_id="second", test_command=(python_bin, "-c", "pass")
    )
    with LocalExecutor(worktrees=worktrees, runner=runner, max_workers=1) as executor:
        running = executor.submit(first_request)
        assert started.wait(2)
        assert not executor.cancel(running)
        queued = executor.submit(second_request)
        assert executor.status(queued) == "queued"
        assert executor.cancel(queued)
        cancelled = executor.wait(queued)
        release.set()
        assert executor.wait(running).state == "succeeded"
    assert cancelled.state == "cancelled"
    assert runner.calls == 1
    assert not worktrees.worktree_path("second").exists()


def test_sanitized_task_ids_use_distinct_workspaces_and_unowned_leftover_is_rejected(
    git_repo: Path, python_bin: str
) -> None:
    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    runner = FakeRunner()
    request = make_request(
        worktrees, task_id="a:b", test_command=(python_bin, "-c", "pass")
    )
    with LocalExecutor(worktrees=worktrees, runner=runner) as executor:
        handle = executor.submit(request)
        assert executor.wait(handle).state == "succeeded"
        executor.resolve_review("a:b", 1)
        second_request = make_request(
            worktrees, task_id="a?b", test_command=(python_bin, "-c", "pass")
        )
        second_handle = executor.submit(second_request)
        assert executor.wait(second_handle).state == "succeeded"
        assert worktrees.worktree_path("a:b").is_dir()
        assert worktrees.worktree_path("a?b").is_dir()
        assert worktrees.worktree_path("a:b") != worktrees.worktree_path("a?b")
        assert worktrees.branch_name("a:b") != worktrees.branch_name("a?b")

    orphan_worktrees = WorktreeManager(git_repo, git_repo / "orphan-workspaces")
    orphan_worktrees.create("orphan")
    orphan_request = make_request(
        orphan_worktrees, task_id="orphan", test_command=(python_bin, "-c", "pass")
    )
    with LocalExecutor(worktrees=orphan_worktrees, runner=FakeRunner()) as executor:
        with pytest.raises(ExecutionConflictError, match="unowned workspace"):
            executor.submit(orphan_request)
    assert orphan_worktrees.worktree_path("orphan").is_dir()


def test_retry_requires_review_authorization_and_reuses_owned_workspace(
    git_repo: Path, python_bin: str
) -> None:
    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    runner = FakeRunner()
    first_request = make_request(
        worktrees, task_id="retry", attempt=1, test_command=(python_bin, "-c", "pass")
    )
    with LocalExecutor(worktrees=worktrees, runner=runner) as executor:
        first = executor.submit(first_request)
        assert executor.wait(first).state == "succeeded"
        next_request = make_request(
            worktrees,
            task_id="retry",
            attempt=2,
            test_command=(python_bin, "-c", "pass"),
        )
        with pytest.raises(ExecutionConflictError, match="still under review"):
            executor.submit(next_request)
        executor.resolve_review("retry", 1, retry=True)
        second = executor.submit(next_request)
        assert executor.wait(second).state == "succeeded"
    assert runner.calls == 2
    assert (worktrees.worktree_path("retry") / "output.txt").read_text(
        encoding="utf-8"
    ) == "do the work"


def test_invalid_request_and_unknown_handle_fail_fast(
    git_repo: Path, python_bin: str
) -> None:
    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    request = make_request(worktrees, test_command=(python_bin, "-c", "pass"))
    with LocalExecutor(worktrees=worktrees, runner=FakeRunner()) as executor:
        for invalid in (
            replace(request, attempt=0),
            replace(request, base_sha="abcd"),
            replace(request, test_command=()),
            replace(request, test_timeout_s=math.inf),
        ):
            with pytest.raises(ExecutionRequestError):
                executor.submit(invalid)
        with pytest.raises(ExecutionRequestError, match="unknown repository"):
            executor.submit(replace(request, repo_id=str(git_repo.parent)))
        with pytest.raises(ExecutionNotFoundError):
            executor.status(type(executor.submit(request))(execution_id="missing"))
