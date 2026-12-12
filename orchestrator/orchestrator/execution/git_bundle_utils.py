"""Shared Git command and revision validation for bundle operations."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from orchestrator.execution.worktree_manager import GIT_TIMEOUT_S

_FULL_SHA_RE = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")


class GitBundleError(RuntimeError):
    """Raised when a Git bundle cannot be safely verified or imported."""


def _validate_sha(sha: str, name: str) -> str:
    if not _FULL_SHA_RE.fullmatch(sha):
        raise GitBundleError(f"{name} must be a full Git commit ID")
    return sha.lower()


def _require_git(
    args: list[str], *, cwd: Path, action: str, stdin: str | None = None
) -> str:
    proc = _run_git(args, cwd=cwd, stdin=stdin)
    if proc.returncode != 0:
        raise GitBundleError(f"git {action} failed: {proc.stderr.strip()}")
    return proc.stdout


def _run_git(
    args: list[str], *, cwd: Path, stdin: str | None = None
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            shell=False,
            input=stdin,
            capture_output=True,
            text=True,
            check=False,
            timeout=GIT_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GitBundleError(f"git {' '.join(args)} failed: {exc}") from exc


def _is_ancestor(repo_root: Path, ancestor: str, commit: str) -> bool:
    proc = _run_git(["merge-base", "--is-ancestor", ancestor, commit], cwd=repo_root)
    if proc.returncode not in (0, 1):
        raise GitBundleError(
            f"could not verify worker commit ancestry: {proc.stderr.strip()}"
        )
    return proc.returncode == 0
