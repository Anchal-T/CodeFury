"""Tests for the eval replayer (Phase 12): level-0 tasks from a past run are
re-dispatched through the current pipeline into an isolated eval workspace.
No merging, no writes to the source DB, worktrees cleaned up by default."""

import subprocess
from pathlib import Path

import pytest
from orchestrator.contracts import Report, Task
from orchestrator.eval.replay import EvalRunner, ReplayResult
from orchestrator.execution.cli_runner import AgentCliRunner
from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.memory.store import StateStore

FAKE_WORKER = Path(__file__).resolve().parents[2] / "scripts" / "fake_worker.py"


def _git(args: list[str], cwd: Path) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, text=True, shell=False
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


@pytest.fixture()
def git_repo(tmp_path: Path, git_init) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    git_init(root)
    (root / "README.md").write_text("init\n", encoding="utf-8")
    _git(["add", "-A"], cwd=root)
    _git(["commit", "-m", "init"], cwd=root)
    return root


@pytest.fixture()
def eval_store(tmp_path: Path) -> StateStore:
    store = StateStore(tmp_path / "data" / "eval.db")
    store.init_schema()
    yield store
    store.close()


def make_task(task_id: str = "w-1") -> Task:
    return Task(
        id=task_id,
        parent_id=None,
        level=0,
        goal=f"goal {task_id}",
        deliverable="d",
        dependencies=[],
        status="done",
        assigned_to=None,
    )


def make_runner(python_bin: str) -> AgentCliRunner:
    return AgentCliRunner(command=[python_bin, str(FAKE_WORKER)])


def run_replays(runner: EvalRunner, tasks: list[Task]) -> list[ReplayResult]:
    try:
        return runner.run(tasks)
    finally:
        runner.executor.shutdown()


def make_eval_runner(
    git_repo: Path,
    eval_store: StateStore,
    python_bin: str,
    tmp_path: Path,
    **kwargs: object,
) -> EvalRunner:
    worktrees = WorktreeManager(
        git_repo, tmp_path / "eval-workspaces", branch_prefix="orchestrator/eval-"
    )
    executor = LocalExecutor(
        worktrees=worktrees,
        runner=make_runner(python_bin),
        repo_id=str(git_repo.resolve()),
    )
    return EvalRunner(
        store=eval_store,
        worktrees=worktrees,
        executor=executor,
        repo_id=executor.repo_id,
        worker_timeout_s=executor.worker_timeout_s,
        review_resolver=executor.resolve_review,
        test_command=[python_bin, "-c", "print('tests ok')"],
        **kwargs,  # type: ignore[arg-type]
    )


def test_replay_reruns_task_and_persists_report(
    git_repo: Path, eval_store: StateStore, python_bin: str, tmp_path: Path
) -> None:
    runner = make_eval_runner(git_repo, eval_store, python_bin, tmp_path)
    results = run_replays(runner, [make_task("w-1")])

    assert len(results) == 1
    result = results[0]
    assert result.error is None
    assert result.report is not None
    assert result.report.tests_passed
    assert result.report.tokens_used > 0
    # The replayed report landed in the eval store (durability for inspection).
    stored = eval_store.latest_report("w-1")
    assert stored is not None and stored.tests_passed
    # No merging: the toy repo root stays untouched by the replay.
    assert not (git_repo / "module_").exists()


def test_replay_cleans_worktrees_by_default(
    git_repo: Path, eval_store: StateStore, python_bin: str, tmp_path: Path
) -> None:
    runner = make_eval_runner(git_repo, eval_store, python_bin, tmp_path)
    run_replays(runner, [make_task("w-1")])
    assert not (tmp_path / "eval-workspaces" / "worker_w-1").exists()
    assert "orchestrator/eval-w-1" not in _git(["branch", "--list"], cwd=git_repo)


def test_cleanup_failure_preserves_result_and_continues_replaying(
    git_repo: Path,
    eval_store: StateStore,
    python_bin: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    runner = make_eval_runner(git_repo, eval_store, python_bin, tmp_path)
    remove = runner.worktrees.remove

    def remove_with_timeout(task_id: str) -> None:
        if task_id == "w-1":
            raise RuntimeError("git worktree remove timed out")
        remove(task_id)

    monkeypatch.setattr(runner.worktrees, "remove", remove_with_timeout)

    results = run_replays(runner, [make_task("w-1"), make_task("w-2")])

    assert [result.task_id for result in results] == ["w-1", "w-2"]
    assert all(
        result.report is not None and result.report.tests_passed for result in results
    )
    assert "w-1" in caplog.text and "git worktree remove timed out" in caplog.text
    assert not runner.worktrees.worktree_path("w-2").exists()


def test_replay_keep_worktrees_flag_retains_them(
    git_repo: Path, eval_store: StateStore, python_bin: str, tmp_path: Path
) -> None:
    runner = make_eval_runner(
        git_repo, eval_store, python_bin, tmp_path, keep_worktrees=True
    )
    run_replays(runner, [make_task("w-keep")])
    assert (tmp_path / "eval-workspaces" / "worker_w-keep").is_dir()
    assert "orchestrator/eval-w-keep" in _git(["branch", "--list"], cwd=git_repo)


def test_replay_uses_eval_branch_prefix_not_worker_prefix(
    git_repo: Path, eval_store: StateStore, python_bin: str, tmp_path: Path
) -> None:
    """A replay of task 'w-1' must never clobber a real run's
    orchestrator/worker-w-1 branch — eval branches are namespaced."""
    runner = make_eval_runner(git_repo, eval_store, python_bin, tmp_path)
    run_replays(runner, [make_task("w-1")])
    assert "orchestrator/worker-w-1" not in _git(["branch", "--list"], cwd=git_repo)


def test_replay_failure_is_captured_not_raised(
    git_repo: Path, eval_store: StateStore, python_bin: str, tmp_path: Path
) -> None:
    runner = make_eval_runner(git_repo, eval_store, python_bin, tmp_path)
    failing_runner = AgentCliRunner(command=[python_bin, "-c", "raise SystemExit(7)"])
    executor = LocalExecutor(
        worktrees=runner.worktrees,
        runner=failing_runner,
        repo_id=str(git_repo.resolve()),
    )
    failing = EvalRunner(
        store=eval_store,
        worktrees=runner.worktrees,
        executor=executor,
        repo_id=executor.repo_id,
        worker_timeout_s=executor.worker_timeout_s,
        review_resolver=executor.resolve_review,
        test_command=[python_bin, "-c", "print('tests ok')"],
    )
    results = run_replays(failing, [make_task("w-bad")])
    assert results[0].error is None  # pipeline still returns a Report
    assert results[0].report is not None
    assert not results[0].report.tests_passed
    assert any("exited with code 7" in b for b in results[0].report.blockers)


def test_replay_result_holds_task_id_and_report() -> None:
    result = ReplayResult(task_id="w-1", report=None, error="boom")
    assert result.task_id == "w-1" and result.error == "boom"


def test_replay_preserves_unowned_leftover_workspace(
    git_repo: Path, eval_store: StateStore, python_bin: str, tmp_path: Path
) -> None:
    """An eval workspace left by an earlier crash has no owner in this process.
    The replay must surface it as a blocker and leave its files and branch alone."""
    runner = make_eval_runner(git_repo, eval_store, python_bin, tmp_path)
    leftover = runner.worktrees.create("w-1")
    (leftover / "unowned.txt").write_text("earlier work\n", encoding="utf-8")

    results = run_replays(runner, [make_task("w-1")])

    assert results[0].report is not None
    assert not results[0].report.tests_passed
    assert any("unowned workspace" in b for b in results[0].report.blockers)
    assert (leftover / "unowned.txt").read_text(encoding="utf-8") == "earlier work\n"
    assert "orchestrator/eval-w-1" in _git(["branch", "--list"], cwd=git_repo)
