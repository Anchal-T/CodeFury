"""Git bundle synchronization and trusted container-commit tests."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from local_executor_support import _git
from orchestrator.execution import base_git_bundle
from orchestrator.execution.base_git_bundle import (
    create_base_git_bundle,
    has_git_commit,
    import_base_git_bundle,
)
from orchestrator.execution.git_bundle import import_execution_bundle
from orchestrator.execution.git_bundle_utils import GitBundleError
from orchestrator.execution.worktree_manager import WorktreeManager


def _commit(repo: Path, filename: str, content: str, message: str) -> str:
    (repo / filename).write_text(content, encoding="utf-8")
    _git(["add", filename], cwd=repo)
    _git(["commit", "-m", message], cwd=repo)
    return _git(["rev-parse", "HEAD"], cwd=repo)


def _new_repo(root: Path, git_init) -> Path:
    root.mkdir()
    git_init(root)
    _commit(root, "README.md", "initial\n", "initial")
    return root


def test_missing_base_can_be_imported_and_pinned_without_moving_head(
    tmp_path: Path, git_init
) -> None:
    source = _new_repo(tmp_path / "source", git_init)
    service = tmp_path / "service"
    clone = subprocess.run(
        ["git", "clone", "--no-hardlinks", str(source), str(service)],
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    assert clone.returncode == 0, clone.stderr
    old_service_head = _git(["rev-parse", "HEAD"], cwd=service)
    base_sha = _commit(source, "merged.txt", "from manager\n", "merged task")

    bundle = create_base_git_bundle(source, base_sha)
    assert not _git(
        [
            "for-each-ref",
            "--format=%(refname)",
            "refs/orchestrator/incoming/base-source-*",
        ],
        cwd=source,
    )
    assert not has_git_commit(service, base_sha)
    import_base_git_bundle(service, bundle, base_sha)
    import_base_git_bundle(service, bundle, base_sha)

    assert has_git_commit(service, base_sha)
    assert _git(["rev-parse", "HEAD"], cwd=service) == old_service_head
    assert (
        _git(["rev-parse", "refs/orchestrator/bases/" + base_sha], cwd=service)
        == base_sha
    )
    assert _git(["rev-list", "--count", base_sha], cwd=service) == "2"


def test_base_bundle_creation_preserves_existing_base_ref(
    tmp_path: Path, git_init
) -> None:
    source = _new_repo(tmp_path / "source", git_init)
    base_sha = _git(["rev-parse", "HEAD"], cwd=source)
    other_sha = _commit(source, "other.txt", "other\n", "other")
    base_ref = f"refs/orchestrator/bases/{base_sha}"
    _git(["update-ref", base_ref, other_sha], cwd=source)

    assert create_base_git_bundle(source, base_sha).startswith(b"# v2 git bundle")
    assert _git(["rev-parse", base_ref], cwd=source) == other_sha


def test_source_base_ref_is_removed_when_bundle_creation_fails(
    tmp_path: Path, git_init, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _new_repo(tmp_path / "source", git_init)
    base_sha = _git(["rev-parse", "HEAD"], cwd=source)
    original_require_git = base_git_bundle._require_git

    def fail_bundle_creation(args: list[str], *, cwd: Path, action: str) -> str:
        if action == "create base bundle":
            raise GitBundleError("simulated bundle failure")
        return original_require_git(args, cwd=cwd, action=action)

    monkeypatch.setattr(base_git_bundle, "_require_git", fail_bundle_creation)
    with pytest.raises(GitBundleError, match="simulated bundle failure"):
        create_base_git_bundle(source, base_sha)

    assert not _git(
        [
            "for-each-ref",
            "--format=%(refname)",
            "refs/orchestrator/incoming/base-source-*",
        ],
        cwd=source,
    )


def test_base_bundle_rejects_wrong_commit_and_corrupt_data(
    tmp_path: Path, git_init
) -> None:
    source = _new_repo(tmp_path / "source", git_init)
    service = _new_repo(tmp_path / "service", git_init)
    expected = _commit(source, "expected.txt", "expected\n", "expected")
    service_head = _git(["rev-parse", "HEAD"], cwd=service)
    wrong = _commit(source, "wrong.txt", "wrong\n", "wrong")
    bundle = create_base_git_bundle(source, expected)

    with pytest.raises(GitBundleError, match="does not advertise"):
        import_base_git_bundle(service, bundle, wrong)
    with pytest.raises(GitBundleError, match="header"):
        import_base_git_bundle(service, b"not a bundle", expected)
    assert _git(["rev-parse", "HEAD"], cwd=service) == service_head
    assert not has_git_commit(service, expected)


def test_container_bundle_becomes_service_authored_commit_and_worktree(
    tmp_path: Path, git_init
) -> None:
    repo = _new_repo(tmp_path / "service", git_init)
    base_sha = _git(["rev-parse", "HEAD"], cwd=repo)
    worktrees = WorktreeManager(repo, tmp_path / "workspaces")
    worktree = worktrees.create("container-task", base_sha)

    container_repo = tmp_path / "container-checkout"
    clone = subprocess.run(
        ["git", "clone", "--no-hardlinks", str(repo), str(container_repo)],
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    assert clone.returncode == 0, clone.stderr
    _git(["checkout", "--detach", base_sha], cwd=container_repo)
    _commit(container_repo, "generated.bin", "container result\x00\n", "temporary")
    transfer_sha = _git(["rev-parse", "HEAD"], cwd=container_repo)
    _git(["update-ref", "refs/codefury/transfer", transfer_sha], cwd=container_repo)
    bundle_path = tmp_path / "result.bundle"
    _git(
        [
            "bundle",
            "create",
            str(bundle_path),
            "refs/codefury/transfer",
            f"^{base_sha}",
        ],
        cwd=container_repo,
    )

    trusted_sha = import_execution_bundle(
        repo,
        bundle_path,
        base_sha=base_sha,
        expected_transfer_sha=transfer_sha,
        commit_message="trusted service commit",
    )
    worktrees.reset_to_commit("container-task", base_sha, trusted_sha)

    assert trusted_sha != transfer_sha
    assert _git(["rev-parse", "HEAD"], cwd=repo) == base_sha
    assert _git(["rev-parse", "HEAD"], cwd=worktree) == trusted_sha
    assert (worktree / "generated.bin").read_bytes() == b"container result\x00\n"
    assert "trusted service commit" in _git(
        ["show", "-s", "--format=%s", trusted_sha], cwd=repo
    )
    assert worktrees.changed_files("container-task", base_sha) == ["generated.bin"]


def test_execution_bundle_rejects_wrong_tip_without_advancing_worktree(
    tmp_path: Path, git_init
) -> None:
    repo = _new_repo(tmp_path / "service", git_init)
    base_sha = _git(["rev-parse", "HEAD"], cwd=repo)
    container_repo = tmp_path / "container-checkout"
    clone = subprocess.run(
        ["git", "clone", "--no-hardlinks", str(repo), str(container_repo)],
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    assert clone.returncode == 0, clone.stderr
    transfer_sha = _commit(container_repo, "generated.txt", "data\n", "transfer")
    _git(["update-ref", "refs/codefury/transfer", transfer_sha], cwd=container_repo)
    bundle_path = tmp_path / "result.bundle"
    _git(
        [
            "bundle",
            "create",
            str(bundle_path),
            "refs/codefury/transfer",
            f"^{base_sha}",
        ],
        cwd=container_repo,
    )

    with pytest.raises(GitBundleError, match="transfer mismatch"):
        import_execution_bundle(
            repo,
            bundle_path,
            base_sha=base_sha,
            expected_transfer_sha="f" * len(base_sha),
            commit_message="must not commit",
        )
    assert _git(["rev-parse", "HEAD"], cwd=repo) == base_sha
    assert not _git(
        ["for-each-ref", "--format=%(refname)", "refs/orchestrator/incoming"],
        cwd=repo,
    )
