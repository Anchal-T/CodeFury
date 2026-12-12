"""Create and verify Git bundles used to return worker commits to the Manager."""

from __future__ import annotations

import tempfile
from pathlib import Path
from uuid import uuid4

from orchestrator.execution.base_git_bundle import has_git_commit
from orchestrator.execution.git_bundle_utils import (
    GitBundleError,
    _is_ancestor,
    _require_git,
    _run_git,
    _validate_sha,
)


def import_execution_bundle(
    repo_root: Path,
    bundle_path: Path,
    *,
    base_sha: str,
    expected_transfer_sha: str,
    commit_message: str,
) -> str:
    """Verify one container transfer commit and create a trusted service commit."""
    normalized_base = _validate_sha(base_sha, "base_sha")
    normalized_tip = _validate_sha(expected_transfer_sha, "transfer_sha")
    if not has_git_commit(repo_root, normalized_base):
        raise GitBundleError(
            f"requested base commit is not available: {normalized_base}"
        )
    if not bundle_path.is_file():
        raise GitBundleError("container result bundle is missing")

    incoming_ref = f"refs/orchestrator/incoming/result-{uuid4().hex}"
    try:
        _require_git(
            [
                "fetch",
                "--no-tags",
                str(bundle_path),
                f"refs/codefury/transfer:{incoming_ref}",
            ],
            cwd=repo_root,
            action="fetch container result bundle",
        )
        fetched_sha = _require_git(
            ["rev-parse", "--verify", incoming_ref],
            cwd=repo_root,
            action="resolve container transfer commit",
        ).strip()
        if fetched_sha.lower() != normalized_tip:
            raise GitBundleError(
                f"container transfer mismatch: expected {normalized_tip}, got {fetched_sha}"
            )
        parents = _require_git(
            ["rev-list", "--parents", "-n", "1", fetched_sha],
            cwd=repo_root,
            action="inspect container transfer parents",
        ).split()
        if len(parents) != 2 or parents[1].lower() != normalized_base:
            raise GitBundleError(
                "container transfer must be a single commit based directly on the requested SHA"
            )
        if not has_git_commit(repo_root, fetched_sha):
            raise GitBundleError(
                "container result bundle is missing required Git objects"
            )

        tree_sha = _require_git(
            ["rev-parse", "--verify", f"{fetched_sha}^{{tree}}"],
            cwd=repo_root,
            action="resolve container result tree",
        ).strip()
        base_tree = _require_git(
            ["rev-parse", "--verify", f"{normalized_base}^{{tree}}"],
            cwd=repo_root,
            action="resolve base tree",
        ).strip()
        if tree_sha.lower() == base_tree.lower():
            return normalized_base
        return _require_git(
            [
                "-c",
                "user.name=CodeFury Worker Service",
                "-c",
                "user.email=worker-service@codefury.invalid",
                "commit-tree",
                tree_sha,
                "-p",
                normalized_base,
                "-m",
                commit_message,
            ],
            cwd=repo_root,
            action="create trusted worker commit",
        ).strip()
    finally:
        _run_git(["update-ref", "-d", incoming_ref], cwd=repo_root)


def verify_execution_bundle(
    repo_root: Path, bundle: bytes, *, base_sha: str, expected_sha: str
) -> None:
    """Verify durable bundle bytes contain the expected commit and base."""
    normalized_base = _validate_sha(base_sha, "base_sha")
    normalized_tip = _validate_sha(expected_sha, "expected_sha")
    if not has_git_commit(repo_root, normalized_base):
        raise GitBundleError(f"bundle base commit is unavailable: {normalized_base}")
    with tempfile.TemporaryDirectory(prefix="codefury-bundle-verify-") as temp_dir:
        bundle_path = Path(temp_dir) / "execution.bundle"
        bundle_path.write_bytes(bundle)
        _require_git(
            ["bundle", "verify", str(bundle_path)],
            cwd=repo_root,
            action="verify durable execution bundle",
        )
        heads = _require_git(
            ["bundle", "list-heads", str(bundle_path)],
            cwd=repo_root,
            action="list durable execution bundle heads",
        ).splitlines()
    head_shas = {line.split()[0].lower() for line in heads if line.split()}
    if normalized_tip.lower() not in head_shas:
        raise GitBundleError(
            f"durable bundle does not contain expected commit {normalized_tip}"
        )
    if not _is_ancestor(repo_root, normalized_base, normalized_tip):
        raise GitBundleError("durable bundle commit is not based on the requested base")


def create_git_bundle(
    repo_root: Path, branch: str, base_sha: str, expected_sha: str
) -> bytes | None:
    """Bundle a worker branch's commits after ``base_sha``.

    The base commit is a bundle prerequisite; the receiving repository must
    already contain it. A no-op execution needs no bundle.
    """
    ref = f"refs/heads/{branch}"
    actual_sha = _require_git(
        ["rev-parse", "--verify", ref], cwd=repo_root, action="resolve worker ref"
    ).strip()
    if actual_sha.lower() != expected_sha.lower():
        raise GitBundleError(
            f"worker ref {ref} moved: expected {expected_sha}, got {actual_sha}"
        )
    if actual_sha.lower() == base_sha.lower():
        return None
    if not _is_ancestor(repo_root, base_sha, actual_sha):
        raise GitBundleError("worker commit is not based on the requested base SHA")

    with tempfile.TemporaryDirectory(prefix="orchestrator-bundle-") as temp_dir:
        bundle_path = Path(temp_dir) / "execution.bundle"
        _require_git(
            ["bundle", "create", str(bundle_path), ref, f"^{base_sha}"],
            cwd=repo_root,
            action="create worker bundle",
        )
        return bundle_path.read_bytes()


def import_git_bundle(
    repo_root: Path,
    bundle: bytes | None,
    *,
    branch: str,
    base_sha: str,
    expected_sha: str,
    previous_sha: str | None = None,
) -> None:
    """Import a reviewed worker tip into the orchestrator's local branch.

    A supplied ``previous_sha`` permits replacing only the exact previously
    imported tip after the Manager authorized a retry. Repeating an import of
    the same commit is idempotent.
    """
    if (
        not branch.startswith(("orchestrator/worker-", "orchestrator/eval-"))
        or branch.count("/") != 1
    ):
        raise GitBundleError("bundle destination must be an isolated worker branch")
    expected_sha = _validate_sha(expected_sha, "expected_sha")
    base_sha = _validate_sha(base_sha, "base_sha")
    ref = f"refs/heads/{branch}"
    _require_git(["check-ref-format", ref], cwd=repo_root, action="validate worker ref")
    if _run_git(["symbolic-ref", "-q", ref], cwd=repo_root).returncode == 0:
        raise GitBundleError("worker ref must not be symbolic")
    temp_ref = f"refs/orchestrator/incoming/{uuid4().hex}"

    if bundle is None:
        if expected_sha.lower() != base_sha.lower():
            raise GitBundleError("worker bundle is missing for a non-base commit")
        _require_git(
            ["cat-file", "-e", f"{expected_sha}^{{commit}}"],
            cwd=repo_root,
            action="resolve no-op worker commit",
        )
    else:
        with tempfile.TemporaryDirectory(prefix="orchestrator-import-") as temp_dir:
            bundle_path = Path(temp_dir) / "execution.bundle"
            bundle_path.write_bytes(bundle)
            # Fetch validates the bundle and imports only the requested ref.
            _require_git(
                ["fetch", "--no-tags", str(bundle_path), f"{ref}:{temp_ref}"],
                cwd=repo_root,
                action="fetch worker bundle",
            )
            try:
                fetched_sha = _require_git(
                    ["rev-parse", "--verify", temp_ref],
                    cwd=repo_root,
                    action="resolve fetched worker commit",
                ).strip()
                if fetched_sha.lower() != expected_sha.lower():
                    raise GitBundleError(
                        f"fetched commit mismatch: expected {expected_sha}, got {fetched_sha}"
                    )
                if not _is_ancestor(repo_root, base_sha, fetched_sha):
                    raise GitBundleError(
                        "worker commit is not based on the requested base SHA"
                    )
                _set_reviewed_ref(
                    repo_root,
                    ref=ref,
                    expected_sha=expected_sha,
                    previous_sha=previous_sha,
                )
            finally:
                _run_git(["update-ref", "-d", temp_ref], cwd=repo_root)
            return

    _set_reviewed_ref(
        repo_root,
        ref=ref,
        expected_sha=expected_sha,
        previous_sha=previous_sha,
    )


def _set_reviewed_ref(
    repo_root: Path, *, ref: str, expected_sha: str, previous_sha: str | None
) -> None:
    current = _run_git(["rev-parse", "--verify", "--quiet", ref], cwd=repo_root)
    if current.returncode == 0:
        current_sha = current.stdout.strip()
        if current_sha.lower() == expected_sha.lower():
            return
        if previous_sha is None or current_sha.lower() != previous_sha.lower():
            raise GitBundleError(
                f"ref {ref} already exists at {current_sha}; refusing to replace it"
            )
        _require_git(
            ["update-ref", "--no-deref", ref, expected_sha, current_sha],
            cwd=repo_root,
            action="update reviewed worker ref",
        )
        return
    if previous_sha is not None and previous_sha.lower() != expected_sha.lower():
        raise GitBundleError(
            f"previous worker ref {ref} is missing at expected SHA {previous_sha}"
        )
    _require_git(
        ["update-ref", "--no-deref", ref, expected_sha, "0" * len(expected_sha)],
        cwd=repo_root, action="create worker ref"
    )
