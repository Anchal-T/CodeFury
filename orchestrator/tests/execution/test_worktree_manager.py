"""Tests for orchestrator.execution.worktree_manager against a temp git repo."""

import subprocess
from pathlib import Path

import pytest
from orchestrator.contracts import CONFLICT_BLOCKER_PREFIX
from orchestrator.execution.merge_errors import MergeConflictError
from orchestrator.execution.worktree_manager import (
    WorktreeManager,
    find_repo_root,
    sanitize_worker_id,
)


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
def manager(git_repo: Path) -> WorktreeManager:
    return WorktreeManager(git_repo, git_repo / "workspaces")


def test_sanitize_worker_id_strips_invalid_chars() -> None:
    assert ":" not in sanitize_worker_id("a:b*c?")
    assert sanitize_worker_id("simple-id_1") == "simple-id_1"
    assert sanitize_worker_id("") == "unknown"


def test_create_makes_worktree_and_branch(
    manager: WorktreeManager, git_repo: Path
) -> None:
    path = manager.create("w1")
    assert path == git_repo / "workspaces" / "worker_w1"
    assert manager.branch_name("w1") == "orchestrator/worker-w1"
    assert path.is_dir()
    assert "orchestrator/worker-w1" in _git(["branch", "--list"], cwd=git_repo)
    assert str(path) in _git(["worktree", "list"], cwd=git_repo)


def test_sanitized_ids_get_distinct_usable_worktrees(
    manager: WorktreeManager, git_repo: Path
) -> None:
    first_id, second_id = "a:b", "a?b"
    first_branch = manager.branch_name(first_id)
    second_branch = manager.branch_name(second_id)
    first_path = manager.worktree_path(first_id)
    second_path = manager.worktree_path(second_id)

    assert first_branch != second_branch
    assert first_path != second_path
    assert manager.create(first_id) == first_path
    assert manager.create(second_id) == second_path
    assert first_path.is_dir()
    assert second_path.is_dir()
    branches = _git(["branch", "--list"], cwd=git_repo)
    assert first_branch in branches
    assert second_branch in branches


def test_branch_prefix_namespaces_eval_branches(git_repo: Path, tmp_path: Path) -> None:
    """Phase 12: eval replays reuse task ids — a custom branch prefix keeps
    their branches from clobbering real worker branches."""
    eval_manager = WorktreeManager(
        git_repo, tmp_path / "eval-ws", branch_prefix="orchestrator/eval-"
    )
    path = eval_manager.create("w1")
    assert path.is_dir()
    assert "orchestrator/eval-w1" in _git(["branch", "--list"], cwd=git_repo)
    assert "orchestrator/worker-w1" not in _git(["branch", "--list"], cwd=git_repo)


def test_remove_clears_worktree_and_branch(
    manager: WorktreeManager, git_repo: Path
) -> None:
    """Phase 12 eval cleanup: remove() takes the worktree and its branch
    down so replays of the same id stay hermetic."""
    path = manager.create("w1")
    (path / "feature.txt").write_text("x\n", encoding="utf-8")
    manager.commit("w1", "worker change")
    manager.remove("w1")
    assert not path.exists()
    assert "orchestrator/worker-w1" not in _git(["branch", "--list"], cwd=git_repo)


def test_changed_files_lists_worker_changes(
    manager: WorktreeManager, git_repo: Path
) -> None:
    """Phase 11 critic input: the files the worker branch changed relative to
    where it was cut (Phase 11)."""
    path = manager.create("w1")
    (path / "feature.py").write_text("x\n", encoding="utf-8")
    (path / "src").mkdir()
    (path / "src" / "app.py").write_text("y\n", encoding="utf-8")
    manager.commit("w1", "worker change")
    assert manager.changed_files("w1") == ["feature.py", "src/app.py"]


def test_changed_files_empty_for_untouched_worktree(manager: WorktreeManager) -> None:
    manager.create("w1")
    assert manager.commit("w1", "nothing to commit") is False
    assert manager.changed_files("w1") == []


def test_changed_files_survives_base_movement(
    manager: WorktreeManager, git_repo: Path
) -> None:
    """Other workers merging while this one runs must not pollute the diff —
    the comparison anchors at the merge-base, not at current HEAD."""
    path = manager.create("w1")
    (path / "worker.txt").write_text("worker\n", encoding="utf-8")
    manager.commit("w1", "worker change")
    (git_repo / "base.txt").write_text("moved on\n", encoding="utf-8")
    _git(["add", "-A"], cwd=git_repo)
    _git(["commit", "-m", "base moves"], cwd=git_repo)
    assert manager.changed_files("w1") == ["worker.txt"]


def test_create_requires_explicit_reuse_for_retry(manager: WorktreeManager) -> None:
    """A task's retained workspace is replaced only after retry authorization."""
    first = manager.create("w5")
    (first / "leftover.txt").write_text("stale attempt\n", encoding="utf-8")
    manager.commit("w5", "first attempt")

    with pytest.raises(RuntimeError, match="already exists"):
        manager.create("w5")
    assert (first / "leftover.txt").is_file()

    second = manager.create("w5", manager.head_sha(), allow_reuse=True)
    assert second == first
    assert second.is_dir()
    assert not (second / "leftover.txt").exists(), (
        "retry must start from a clean worktree"
    )
    (second / "retry.txt").write_text("fresh\n", encoding="utf-8")
    assert manager.commit("w5", "retry attempt") is True


def test_create_pins_worktree_to_requested_commit(
    manager: WorktreeManager, git_repo: Path
) -> None:
    base_sha = manager.head_sha()
    (git_repo / "later.txt").write_text("later\n", encoding="utf-8")
    _git(["add", "-A"], cwd=git_repo)
    _git(["commit", "-m", "move base"], cwd=git_repo)

    path = manager.create("pinned", base_sha)

    assert _git(["rev-parse", "HEAD"], cwd=path).strip() == base_sha
    assert not (path / "later.txt").exists()


def test_missing_base_commit_does_not_remove_owned_worktree(
    manager: WorktreeManager,
) -> None:
    path = manager.create("owned")
    (path / "keep.txt").write_text("preserve\n", encoding="utf-8")
    manager.commit("owned", "keep workspace")
    before = manager.branch_tip("owned")

    with pytest.raises(RuntimeError, match="resolve commit"):
        manager.create("owned", "0" * 40, allow_reuse=True)

    assert path.is_dir()
    assert (path / "keep.txt").is_file()
    assert manager.branch_tip("owned") == before


def test_merge_rejects_a_branch_tip_changed_after_review(
    manager: WorktreeManager, git_repo: Path
) -> None:
    path = manager.create("reviewed")
    (path / "change.txt").write_text("reviewed\n", encoding="utf-8")
    manager.commit("reviewed", "reviewed change")
    reviewed_tip = manager.branch_tip("reviewed")
    (path / "change.txt").write_text("changed after review\n", encoding="utf-8")
    manager.commit("reviewed", "unreviewed change")

    with pytest.raises(RuntimeError, match="branch changed after review"):
        manager.merge("reviewed", expected_sha=reviewed_tip)

    assert not (git_repo / "change.txt").exists()


def test_merge_brings_changes_into_repo(
    manager: WorktreeManager, git_repo: Path
) -> None:
    manager.create("w2")
    (manager.worktree_path("w2") / "merged.txt").write_text("data\n", encoding="utf-8")
    manager.commit("w2", "add merged")
    manager.merge("w2", expected_sha=manager.branch_tip("w2"))
    assert (git_repo / "merged.txt").read_text(encoding="utf-8") == "data\n"


def test_failed_merge_aborts_and_leaves_repo_clean(
    manager: WorktreeManager, git_repo: Path
) -> None:
    """A conflicted merge must not leave MERGE_HEAD dangling: the repo stays
    clean so subsequent merges (other workers) still work."""
    manager.create("w6")
    (manager.worktree_path("w6") / "conflict.txt").write_text(
        "worker version\n", encoding="utf-8"
    )
    manager.commit("w6", "worker change")
    (git_repo / "conflict.txt").write_text("base version\n", encoding="utf-8")
    _git(["add", "-A"], cwd=git_repo)
    _git(["commit", "-m", "base change"], cwd=git_repo)

    with pytest.raises(RuntimeError):
        manager.merge("w6", expected_sha=manager.branch_tip("w6"))

    status = _git(["status", "--porcelain"], cwd=git_repo)
    assert "UU" not in status, "no unmerged paths may remain"
    assert not (git_repo / ".git" / "MERGE_HEAD").exists()

    # A later worker must still be able to merge cleanly.
    manager.create("w7")
    (manager.worktree_path("w7") / "later.txt").write_text("later\n", encoding="utf-8")
    manager.commit("w7", "later change")
    manager.merge("w7", expected_sha=manager.branch_tip("w7"))
    assert (git_repo / "later.txt").read_text(encoding="utf-8") == "later\n"


def test_merge_conflict_raises_typed_error_naming_files(
    manager: WorktreeManager, git_repo: Path
) -> None:
    """The Domain Lead needs the conflicted paths to write the reconciler goal."""
    manager.create("w8")
    (manager.worktree_path("w8") / "conflict.txt").write_text(
        "worker version\n", encoding="utf-8"
    )
    manager.commit("w8", "worker change")
    (git_repo / "conflict.txt").write_text("base version\n", encoding="utf-8")
    _git(["add", "-A"], cwd=git_repo)
    _git(["commit", "-m", "base change"], cwd=git_repo)

    with pytest.raises(MergeConflictError) as excinfo:
        manager.merge("w8", expected_sha=manager.branch_tip("w8"))
    assert excinfo.value.conflicted_files == ["conflict.txt"]


def test_conflict_blocker_prefix_is_shared_convention() -> None:
    assert CONFLICT_BLOCKER_PREFIX == "merge conflict"


def test_find_repo_root(git_repo: Path) -> None:
    nested = git_repo / "a" / "b"
    nested.mkdir(parents=True)
    assert find_repo_root(nested) == git_repo.resolve()
    outside = (nested.parents[1] / ".." / "..").resolve()
    if any((candidate / ".git").exists() for candidate in (outside, *outside.parents)):
        pytest.skip("temporary directory is nested inside another git repository")
    with pytest.raises(RuntimeError):
        find_repo_root(outside)
