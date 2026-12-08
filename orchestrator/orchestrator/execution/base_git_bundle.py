"""Synchronize exact base commits between the orchestrator and Worker Service."""

from __future__ import annotations

import tempfile
from pathlib import Path
from uuid import uuid4

from orchestrator.execution.git_bundle_utils import (
    GitBundleError,
    _require_git,
    _run_git,
    _validate_sha,
)


def has_git_commit(repo_root: Path, sha: str) -> bool:
    """Return whether a commit and its complete reachable object graph exist."""
    normalized = _validate_sha(sha, "base_sha")
    commit = _run_git(["cat-file", "-e", f"{normalized}^{{commit}}"], cwd=repo_root)
    if commit.returncode != 0:
        return False
    complete = _run_git(
        ["rev-list", "--objects", "--missing=error", normalized], cwd=repo_root
    )
    return complete.returncode == 0


def create_base_git_bundle(repo_root: Path, base_sha: str) -> bytes:
    """Create a self-contained bundle containing a base commit and its history."""
    normalized = _validate_sha(base_sha, "base_sha")
    _require_git(
        ["cat-file", "-e", f"{normalized}^{{commit}}"],
        cwd=repo_root,
        action="resolve base commit",
    )
    ref = f"refs/orchestrator/incoming/base-source-{uuid4().hex}"
    _require_git(
        ["update-ref", ref, normalized], cwd=repo_root, action="pin base commit"
    )
    try:
        with tempfile.TemporaryDirectory(
            prefix="orchestrator-base-bundle-"
        ) as temp_dir:
            bundle_path = Path(temp_dir) / "base.bundle"
            _require_git(
                ["bundle", "create", str(bundle_path), ref],
                cwd=repo_root,
                action="create base bundle",
            )
            return bundle_path.read_bytes()
    finally:
        _run_git(["update-ref", "-d", ref, normalized], cwd=repo_root)


def import_base_git_bundle(repo_root: Path, bundle: bytes, base_sha: str) -> None:
    """Import and pin a self-contained bundle for the exact requested base."""
    normalized = _validate_sha(base_sha, "base_sha")
    if not bundle:
        raise GitBundleError("base commit bundle is empty")
    if has_git_commit(repo_root, normalized):
        _pin_base(repo_root, normalized)
        return

    with tempfile.TemporaryDirectory(prefix="orchestrator-base-import-") as temp_dir:
        bundle_path = Path(temp_dir) / "base.bundle"
        bundle_path.write_bytes(bundle)
        _reject_bundle_prerequisites(bundle)
        source_ref = _advertised_base_ref(repo_root, bundle_path, normalized)

        incoming_ref = f"refs/orchestrator/incoming/base-import-{uuid4().hex}"
        try:
            _require_git(
                [
                    "fetch",
                    "--no-tags",
                    str(bundle_path),
                    f"{source_ref}:{incoming_ref}",
                ],
                cwd=repo_root,
                action="fetch base bundle",
            )
            fetched_sha = _require_git(
                ["rev-parse", "--verify", incoming_ref],
                cwd=repo_root,
                action="resolve fetched base commit",
            ).strip()
            if fetched_sha.lower() != normalized:
                raise GitBundleError(
                    f"fetched base mismatch: expected {normalized}, got {fetched_sha}"
                )
            if not has_git_commit(repo_root, normalized):
                raise GitBundleError("base bundle is missing required Git objects")
            _pin_base(repo_root, normalized)
        finally:
            _run_git(["update-ref", "-d", incoming_ref], cwd=repo_root)


def _advertised_base_ref(repo_root: Path, bundle_path: Path, base_sha: str) -> str:
    heads = _require_git(
        ["bundle", "list-heads", str(bundle_path)],
        cwd=repo_root,
        action="list base bundle heads",
    )
    prefix = "refs/orchestrator/incoming/base-source-"
    for line in heads.splitlines():
        parts = line.split()
        if (
            len(parts) == 2
            and parts[0].lower() == base_sha
            and parts[1].startswith(prefix)
        ):
            return parts[1]
    raise GitBundleError(f"base bundle does not advertise {base_sha} at {prefix}*")


def _pin_base(repo_root: Path, base_sha: str) -> None:
    ref = f"refs/orchestrator/bases/{base_sha}"
    current = _run_git(["rev-parse", "--verify", "--quiet", ref], cwd=repo_root)
    if current.returncode == 0:
        if current.stdout.strip().lower() != base_sha.lower():
            raise GitBundleError(f"pinned base ref {ref} points to another commit")
        return
    _require_git(["update-ref", ref, base_sha], cwd=repo_root, action="pin base commit")


def _reject_bundle_prerequisites(bundle: bytes) -> None:
    header = bundle.split(b"PACK", 1)[0]
    if not header.startswith((b"# v2 git bundle", b"# v3 git bundle")):
        raise GitBundleError("invalid Git bundle header")
    if any(line.startswith(b"-") for line in header.splitlines()):
        raise GitBundleError("base bundle must not depend on prerequisite commits")
