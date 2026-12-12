"""Git worktree isolation for workers (plan §3.4).

Each worker gets ``workspaces/worker_<id>/`` on its own branch; the pipeline
commits the worker's changes there, and a Manager (Phase 2) reviews the diff
and merges (``git merge --no-ff``) or leaves the worktree for the next
attempt. All git calls are list-form
subprocess invocations with shell=False so this works on Linux and Windows.
"""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
import subprocess
from pathlib import Path

from orchestrator.execution.merge_errors import (
    MergeConflictError,
    parse_conflicted_files,
)

logger = logging.getLogger(__name__)

_BRANCH_PREFIX = "orchestrator/worker-"
_FULL_SHA_RE = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")
# Characters that are invalid in Windows paths or problematic in branch names.
_INVALID_CHARS = '<>:"\\|?*'
#: A hung git call must not pin a worker-concurrency slot forever.
GIT_TIMEOUT_S = 300.0


def sanitize_worker_id(worker_id: str) -> str:
    """Make a worker id safe as a path segment and branch name on both OSes."""
    cleaned = "".join("-" if ch in _INVALID_CHARS else ch for ch in worker_id)
    return (
        "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in cleaned)
        or "unknown"
    )


def _worker_name_component(worker_id: str) -> str:
    sanitized = sanitize_worker_id(worker_id)
    if sanitized == worker_id:
        return sanitized
    # '+' is not emitted by sanitize_worker_id, so encoded and safe IDs stay distinct.
    digest = hashlib.sha256(worker_id.encode("utf-8")).hexdigest()
    return f"{sanitized}+{digest}"


def find_repo_root(start: Path) -> Path:
    """Walk up from start to the enclosing git repository root."""
    current = start.resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    raise RuntimeError(f"no git repository root found above {start}")


class WorktreeManager:
    """Creates, commits, and merges per-worker git worktrees.

    ``branch_prefix`` namespaces the per-task branches; eval replays (Phase
    12) pass ``orchestrator/eval-`` so replaying a task id never clobbers a
    real run's worker branch.
    """

    def __init__(
        self,
        repo_root: Path,
        workspaces_dir: Path,
        *,
        branch_prefix: str = _BRANCH_PREFIX,
    ) -> None:
        self.repo_root = repo_root
        self.workspaces_dir = workspaces_dir
        self.branch_prefix = branch_prefix

    def _git(self, args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                ["git", *args],
                cwd=str(cwd),
                shell=False,
                capture_output=True,
                text=True,
                timeout=GIT_TIMEOUT_S,
            )
        except subprocess.TimeoutExpired as err:
            raise RuntimeError(
                f"git {' '.join(args)} timed out after {GIT_TIMEOUT_S:.0f}s"
            ) from err

    def _require(self, proc: subprocess.CompletedProcess[str], action: str) -> str:
        if proc.returncode != 0:
            raise RuntimeError(
                f"git {action} failed ({proc.returncode}): {proc.stderr.strip()}"
            )
        return proc.stdout

    def branch_name(self, worker_id: str) -> str:
        return f"{self.branch_prefix}{_worker_name_component(worker_id)}"

    def head_sha(self) -> str:
        return self._require(
            self._git(["rev-parse", "HEAD"], cwd=self.repo_root), "rev-parse HEAD"
        ).strip()

    def branch_tip(self, worker_id: str) -> str:
        branch = self.branch_name(worker_id)
        return self._require(
            self._git(
                ["rev-parse", "--verify", f"refs/heads/{branch}"], cwd=self.repo_root
            ),
            f"rev-parse {branch}",
        ).strip()

    def workspace_exists(self, worker_id: str) -> bool:
        path = self.worktree_path(worker_id)
        branch = self.branch_name(worker_id)
        listing = self._git(["branch", "--list", branch], cwd=self.repo_root)
        self._require(listing, "branch --list")
        return path.exists() or bool(listing.stdout.strip())

    def _registered_worktrees(self) -> dict[str, str | None]:
        output = self._require(
            self._git(["worktree", "list", "--porcelain"], cwd=self.repo_root),
            "worktree list",
        )
        registered: dict[str, str | None] = {}
        path: Path | None = None
        branch: str | None = None
        for line in (*output.splitlines(), ""):
            if line.startswith("worktree "):
                if path is not None:
                    registered[str(path.resolve()).casefold()] = branch
                path = Path(line.removeprefix("worktree "))
                branch = None
            elif line.startswith("branch "):
                branch = line.removeprefix("branch ")
            elif not line and path is not None:
                registered[str(path.resolve()).casefold()] = branch
                path = None
                branch = None
        return registered

    def changed_files(self, worker_id: str, base_sha: str | None = None) -> list[str]:
        """Files the worker branch changed relative to its pinned base.

        When no base is supplied, the merge-base with the current integration
        HEAD preserves the original local-executor behavior.
        """
        branch = self.branch_name(worker_id)
        if base_sha is None:
            base = self._require(
                self._git(["merge-base", "HEAD", branch], cwd=self.repo_root),
                "merge-base",
            ).strip()
        else:
            self._require(
                self._git(
                    ["cat-file", "-e", f"{base_sha}^{{commit}}"], cwd=self.repo_root
                ),
                f"resolve commit {base_sha}",
            )
            base = base_sha
        if not base:
            return []
        output = self._require(
            self._git(["diff", "--name-only", f"{base}..{branch}"], cwd=self.repo_root),
            "diff --name-only",
        )
        return [line.strip() for line in output.splitlines() if line.strip()]

    def worktree_path(self, worker_id: str) -> Path:
        return self.workspaces_dir / f"worker_{_worker_name_component(worker_id)}"

    def create(
        self, worker_id: str, base_sha: str | None = None, *, allow_reuse: bool = False
    ) -> Path:
        """Create a task worktree pinned to a commit.

        Replacing a retained workspace is only allowed when the caller can
        prove ownership and has authorized a retry.
        """
        if base_sha is None:
            base_sha = self.head_sha()
        if not _FULL_SHA_RE.fullmatch(base_sha):
            raise ValueError("base_sha must be a full Git commit ID")
        self._require(
            self._git(["cat-file", "-e", f"{base_sha}^{{commit}}"], cwd=self.repo_root),
            f"resolve commit {base_sha}",
        )

        path = self.worktree_path(worker_id)
        branch = self.branch_name(worker_id)
        listing = self._git(["branch", "--list", branch], cwd=self.repo_root)
        self._require(listing, "branch --list")
        branch_exists = bool(listing.stdout.strip())
        path_exists = path.exists()
        if path_exists or branch_exists:
            if not allow_reuse:
                raise RuntimeError(
                    f"workspace or branch already exists for task {worker_id!r}"
                )

            registered = self._registered_worktrees()
            path_key = str(path.resolve()).casefold()
            registered_branch = registered.get(path_key)
            branch_paths = [
                key for key, ref in registered.items() if ref == f"refs/heads/{branch}"
            ]
            if path_exists and (
                registered_branch != f"refs/heads/{branch}" or not branch_exists
            ):
                raise RuntimeError(
                    f"workspace ownership cannot be verified for task {worker_id!r}"
                )
            if branch_paths and path_key not in branch_paths:
                raise RuntimeError(
                    f"branch is checked out in another workspace for task {worker_id!r}"
                )

            if path_exists:
                self._require(
                    self._git(
                        ["worktree", "remove", "--force", str(path)], cwd=self.repo_root
                    ),
                    f"worktree remove {path}",
                )
            self._require(
                self._git(["worktree", "prune"], cwd=self.repo_root), "worktree prune"
            )
            if branch_exists:
                self._require(
                    self._git(["branch", "-D", branch], cwd=self.repo_root), "branch -D"
                )

        self.workspaces_dir.mkdir(parents=True, exist_ok=True)
        proc = self._git(
            ["worktree", "add", "-b", branch, str(path), base_sha], cwd=self.repo_root
        )
        self._require(proc, f"worktree add {path} {base_sha}")
        return path

    def remove(self, worker_id: str) -> None:
        """Best-effort removal of a worktree and its branch (eval cleanup).

        Tolerates an already-gone worktree or branch so replay cleanup never
        turns into its own failure mode.
        """
        path = self.worktree_path(worker_id)
        if (
            self._git(
                ["worktree", "remove", "--force", str(path)], cwd=self.repo_root
            ).returncode
            != 0
        ):
            shutil.rmtree(path, ignore_errors=True)
        self._git(["worktree", "prune"], cwd=self.repo_root)
        branch = self.branch_name(worker_id)
        if self._git(["branch", "--list", branch], cwd=self.repo_root).stdout.strip():
            self._git(["branch", "-D", branch], cwd=self.repo_root)

    def staged_commit_present(self, worker_id: str, base_sha: str, verified: str) -> bool:
        """Recognize a crash after import, before the journal reached finalizing."""
        path = self.worktree_path(worker_id)
        branch = self._require(
            self._git(["symbolic-ref", "HEAD"], cwd=path), "inspect worker branch"
        ).strip()
        status = self._require(self._git(["status", "--porcelain"], cwd=path), "status")
        if branch != f"refs/heads/{self.branch_name(worker_id)}" or status:
            raise RuntimeError("recovery worktree changed; refusing to overwrite")
        current = self.branch_tip(worker_id)
        if current.lower() == base_sha.lower():
            return False
        # Reimport may change commit timestamps. Nothing else may differ.
        def identity(sha: str) -> str:
            return self._require(
                self._git(["show", "-s", "--format=%T%n%P%n%an%n%ae%n%cn%n%ce%n%B", sha], cwd=path),
                "inspect staged commit",
            )

        if identity(current) != identity(verified):
            raise RuntimeError("recovery branch does not match staged output")
        return True

    def reset_to_commit(self, worker_id: str, base_sha: str, commit_sha: str) -> None:
        """Materialize a verified commit in the reserved worktree and advance its branch."""
        path = self.worktree_path(worker_id)
        current = self._require(
            self._git(["rev-parse", "HEAD"], cwd=path), "rev-parse HEAD"
        ).strip()
        if current.lower() != base_sha.lower():
            raise RuntimeError(
                f"worker worktree moved from requested base {base_sha} to {current}"
            )
        self._require(
            self._git(
                ["cat-file", "-e", f"{commit_sha}^{{commit}}"], cwd=self.repo_root
            ),
            f"resolve commit {commit_sha}",
        )
        self._require(
            self._git(["reset", "--hard", commit_sha], cwd=path),
            f"reset worktree to {commit_sha}",
        )
        actual = self.branch_tip(worker_id)
        if actual.lower() != commit_sha.lower():
            raise RuntimeError(
                f"worker branch moved unexpectedly: expected {commit_sha}, got {actual}"
            )

    def commit(self, worker_id: str, message: str) -> bool:
        """Stage and commit all changes in the worker's worktree.

        Returns True when a commit was created, False when there was nothing
        to commit. The empty check runs `git status --porcelain`, which is
        locale-independent (unlike matching localized "nothing to commit").
        """
        path = self.worktree_path(worker_id)
        status = self._git(["status", "--porcelain"], cwd=path)
        if not status.stdout.strip():
            return False
        self._require(self._git(["add", "-A"], cwd=path), "add")
        self._require(self._git(["commit", "-m", message], cwd=path), "commit")
        return True

    def merge(self, worker_id: str, expected_sha: str) -> None:
        """Merge the reviewed branch only if its tip still matches the review."""
        if not _FULL_SHA_RE.fullmatch(expected_sha):
            raise ValueError("expected_sha must be a full Git commit ID")
        actual_sha = self.branch_tip(worker_id)
        if actual_sha.lower() != expected_sha.lower():
            raise RuntimeError(
                f"worker branch changed after review: expected {expected_sha}, got {actual_sha}"
            )
        proc = self._git(
            [
                "merge",
                "--no-ff",
                self.branch_name(worker_id),
                "-m",
                f"merge(worker): {worker_id}",
            ],
            cwd=self.repo_root,
        )
        if proc.returncode != 0:
            self._git(["merge", "--abort"], cwd=self.repo_root)
            # git writes CONFLICT lines to stdout, fatal errors to stderr.
            output = f"{proc.stdout}\n{proc.stderr}"
            files = parse_conflicted_files(output)
            detail = output.strip()
            if files:
                raise MergeConflictError(
                    f"git merge failed ({proc.returncode}): {detail}", files
                )
            raise RuntimeError(f"git merge failed ({proc.returncode}): {detail}")
