"""Resolve the Git object stores a read-only worker may use as alternates."""

from __future__ import annotations

import subprocess
from pathlib import Path

from orchestrator.execution.worktree_manager import GIT_TIMEOUT_S


def git_object_format(repo_root: Path) -> str:
    """Return the repository's storage object format for compatible checkouts."""
    try:
        proc = subprocess.run(
            ["git", "config", "--local", "--get", "extensions.objectformat"],
            cwd=str(repo_root),
            shell=False,
            capture_output=True,
            text=True,
            check=False,
            timeout=GIT_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"could not resolve Git object format: {exc}") from exc
    if proc.returncode == 1:
        return "sha1"
    if proc.returncode != 0:
        raise RuntimeError(f"git object-format query failed: {proc.stderr.strip()}")
    object_format = proc.stdout.strip()
    if object_format not in {"sha1", "sha256"}:
        raise RuntimeError(f"unsupported Git object format: {object_format!r}")
    return object_format


def git_object_store_paths(repo_root: Path) -> tuple[Path, ...]:
    """Return the primary Git object store and all configured alternates."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--git-path", "objects"],
            cwd=str(repo_root),
            shell=False,
            capture_output=True,
            text=True,
            check=False,
            timeout=GIT_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"could not resolve Git object store: {exc}") from exc
    if proc.returncode != 0:
        raise RuntimeError(f"git rev-parse object store failed: {proc.stderr.strip()}")

    primary = Path(proc.stdout.strip())
    if not primary.is_absolute():
        primary = repo_root / primary

    stores: list[Path] = []
    pending = [primary.resolve()]
    while pending:
        store = pending.pop(0)
        if store in stores:
            continue
        if not store.is_dir():
            raise RuntimeError(f"Git object store does not exist: {store}")
        stores.append(store)
        alternates = store / "info" / "alternates"
        if not alternates.is_file():
            continue
        for line in alternates.read_text(encoding="utf-8").splitlines():
            alternate = Path(line.strip())
            if not alternate.is_absolute():
                alternate = store / alternate
            pending.append(alternate.resolve())
    return tuple(stores)
