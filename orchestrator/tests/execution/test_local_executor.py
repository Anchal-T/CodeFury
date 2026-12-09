"""Outcome tests for LocalExecutor: how a run maps to a terminal result."""

from __future__ import annotations

from pathlib import Path

import pytest
from local_executor_support import FakeRunner, _git, make_request
from orchestrator.execution.executor import ExecutionRequest
from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.runner import Runner, RunnerResult
from orchestrator.execution.runtime import RuntimeResult
from orchestrator.execution.tests_runner import TestResult as RuntimeTestResult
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


def test_success_returns_branch_and_commit_tip(git_repo: Path, python_bin: str) -> None:
    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    runner = FakeRunner()
    request = make_request(
        worktrees, test_command=(python_bin, "-c", "print('tests ok')")
    )
    with LocalExecutor(worktrees=worktrees, runner=runner) as executor:
        handle = executor.submit(request)
        result = executor.wait(handle)

    assert result.state == "succeeded"
    assert result.tests_passed
    assert result.test_exit_code == 0
    assert result.diff_ref == worktrees.branch_name(request.task_id)
    assert result.commit_sha == worktrees.branch_tip(request.task_id)
    assert result.changed_files == ("output.txt",)
    assert (worktrees.worktree_path(request.task_id) / "output.txt").is_file()


def test_noop_keeps_base_commit_as_branch_tip(git_repo: Path, python_bin: str) -> None:
    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    base_sha = worktrees.head_sha()
    runner = FakeRunner(lambda _prompt, _cwd: RunnerResult(0, "", "", False, 0.1))
    request = make_request(
        worktrees, base_sha=base_sha, test_command=(python_bin, "-c", "pass")
    )
    with LocalExecutor(worktrees=worktrees, runner=runner) as executor:
        result = executor.wait(executor.submit(request))
    assert result.state == "succeeded"
    assert result.commit_sha == base_sha


def test_nonzero_worker_exit_fails_after_tests_and_commit(
    git_repo: Path, python_bin: str
) -> None:
    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    runner = FakeRunner(
        lambda _prompt, cwd: (
            (cwd / "partial.txt").write_text("kept\n", encoding="utf-8"),
            RunnerResult(4, "worker output", "worker error", False, 0.2),
        )[1]
    )
    request = make_request(
        worktrees, test_command=(python_bin, "-c", "print('tests still run')")
    )
    with LocalExecutor(worktrees=worktrees, runner=runner) as executor:
        result = executor.wait(executor.submit(request))
    assert result.state == "failed"
    assert result.worker_exit_code == 4
    assert result.test_exit_code == 0
    assert result.commit_sha is not None
    assert (worktrees.worktree_path(request.task_id) / "partial.txt").is_file()


def test_test_failure_and_timeout_are_reported(git_repo: Path, python_bin: str) -> None:
    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    request = make_request(
        worktrees, test_command=(python_bin, "-c", "raise SystemExit(1)")
    )
    with LocalExecutor(worktrees=worktrees, runner=FakeRunner()) as executor:
        result = executor.wait(executor.submit(request))
    assert result.state == "failed"
    assert result.test_exit_code == 1
    assert not result.tests_passed

    timeout_worktrees = WorktreeManager(git_repo, git_repo / "timeout-workspaces")
    timeout_request = make_request(
        timeout_worktrees,
        task_id="timed-out",
        test_command=(python_bin, "-c", "import time; time.sleep(1)"),
        test_timeout_s=0.01,
    )
    with LocalExecutor(worktrees=timeout_worktrees, runner=FakeRunner()) as executor:
        timed_out = executor.wait(executor.submit(timeout_request))
    assert timed_out.state == "timed_out"
    assert timed_out.test_timed_out
    assert timed_out.test_exit_code is None


def test_timeout_takes_precedence_and_blocked_marker_fails(
    git_repo: Path, python_bin: str
) -> None:
    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    timed_runner = FakeRunner(lambda _prompt, _cwd: RunnerResult(1, "", "", True, 10.0))
    request = make_request(
        worktrees, test_command=(python_bin, "-c", "raise SystemExit(1)")
    )
    with LocalExecutor(worktrees=worktrees, runner=timed_runner) as executor:
        result = executor.wait(executor.submit(request))
    assert result.state == "timed_out"
    assert result.worker_timed_out

    blocked_worktrees = WorktreeManager(git_repo, git_repo / "blocked-workspaces")

    def write_blocked(_prompt: str, cwd: Path) -> RunnerResult:
        (cwd / "BLOCKED.md").write_text("needs help\n", encoding="utf-8")
        return RunnerResult(0, "worker ok", "", False, 0.1)

    blocked_request = make_request(
        blocked_worktrees,
        task_id="blocked",
        test_command=(python_bin, "-c", "pass"),
    )
    with LocalExecutor(
        worktrees=blocked_worktrees, runner=FakeRunner(write_blocked)
    ) as executor:
        blocked = executor.wait(executor.submit(blocked_request))
    assert blocked.state == "failed"
    assert blocked.blocked_marker


@pytest.mark.parametrize("fail_import", [False, True])
def test_runtime_blocked_marker_is_reported_without_host_file(
    git_repo: Path, tmp_path: Path, fail_import: bool
) -> None:
    worktrees = WorktreeManager(git_repo, git_repo / "blocked-runtime-workspaces")
    result_bundle = tmp_path / "missing-result.bundle" if fail_import else None
    runtime_result = RuntimeResult(
        worker=RunnerResult(0, "worker ok", "", False, 0.1),
        tests=RuntimeTestResult(passed=True, output="", timed_out=False, returncode=0),
        bundle_path=result_bundle,
        transfer_sha="0" * 40 if fail_import else None,
        blocked_marker=True,
    )

    class BlockedRuntime:
        def prepare(
            self, request: ExecutionRequest, *, repo_root: Path, worktree: Path
        ) -> object:
            del request, repo_root, worktree
            return object()

        def run(
            self, session: object, request: ExecutionRequest, *, runner: Runner
        ) -> RuntimeResult:
            del session, request, runner
            return runtime_result

        def terminate(self, session: object) -> None:
            del session

        def cleanup(self, session: object) -> None:
            del session

    request = make_request(worktrees, test_command=("python", "-c", "pass"))
    with LocalExecutor(
        worktrees=worktrees,
        runner=FakeRunner(),
        runtime=BlockedRuntime(),
    ) as executor:
        result = executor.wait(executor.submit(request))

    assert result.blocked_marker is True
    assert not (worktrees.worktree_path(request.task_id) / "BLOCKED.md").exists()
    if fail_import:
        assert result.state == "failed"
        assert result.error is not None
        assert "container result bundle is missing" in result.error
    else:
        assert result.state == "failed"


def test_runner_exception_becomes_terminal_failure(
    git_repo: Path, python_bin: str
) -> None:
    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")

    def raise_runner(_prompt: str, _cwd: Path) -> RunnerResult:
        raise RuntimeError("runner unavailable")

    request = make_request(worktrees, test_command=(python_bin, "-c", "pass"))
    with LocalExecutor(
        worktrees=worktrees, runner=FakeRunner(raise_runner)
    ) as executor:
        result = executor.wait(executor.submit(request))
    assert result.state == "failed"
    assert result.error is not None
    assert "runner unavailable" in result.error
    assert result.test_exit_code is None
