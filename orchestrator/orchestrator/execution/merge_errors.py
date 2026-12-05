"""Typed merge failures and git merge-output parsing for the worktree manager."""

from __future__ import annotations

import re

# git stderr lines like: CONFLICT (content): Merge conflict in src/app.py
_CONFLICT_LINE_RE = re.compile(r"^CONFLICT \([^)]+\): (.+)$")


class MergeConflictError(RuntimeError):
    """A merge hit conflicts; carries the conflicted file paths for the Lead."""

    def __init__(self, message: str, conflicted_files: list[str]) -> None:
        super().__init__(message)
        self.conflicted_files = conflicted_files


def parse_conflicted_files(stderr: str) -> list[str]:
    """Extract conflicted paths from git merge stderr (deduplicated, sorted)."""
    files: set[str] = set()
    for line in stderr.splitlines():
        match = _CONFLICT_LINE_RE.match(line.strip())
        if not match:
            continue
        detail = match.group(1)
        _, sep, path = detail.rpartition(" in ")
        files.add(path if sep else detail)
    return sorted(files)
