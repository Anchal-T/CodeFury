"""Create and verify Git bundles used to return worker commits to the Manager."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from uuid import uuid4

from orchestrator.execution.worktree_manager import GIT_TIMEOUT_S


class GitBundleError(RuntimeError):
    """Raised when a worker commit bundle cannot be safely verified/imported."""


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
    ref = f"refs/heads/{branch}"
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
            ["update-ref", ref, expected_sha, current_sha],
            cwd=repo_root,
            action="update reviewed worker ref",
        )
        return
    if previous_sha is not None and previous_sha.lower() != expected_sha.lower():
        raise GitBundleError(
            f"previous worker ref {ref} is missing at expected SHA {previous_sha}"
        )
    _require_git(
        ["update-ref", ref, expected_sha], cwd=repo_root, action="create worker ref"
    )


def _is_ancestor(repo_root: Path, ancestor: str, commit: str) -> bool:
    proc = _run_git(["merge-base", "--is-ancestor", ancestor, commit], cwd=repo_root)
    if proc.returncode not in (0, 1):
        raise GitBundleError(
            f"could not verify worker commit ancestry: {proc.stderr.strip()}"
        )
    return proc.returncode == 0


def _require_git(args: list[str], *, cwd: Path, action: str) -> str:
    proc = _run_git(args, cwd=cwd)
    if proc.returncode != 0:
        raise GitBundleError(f"git {action} failed: {proc.stderr.strip()}")
    return proc.stdout


def _run_git(args: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            shell=False,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GitBundleError(f"git {' '.join(args)} failed: {exc}") from exc
