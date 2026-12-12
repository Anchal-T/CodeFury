"""Trusted, local Git publication. Workers cannot supply refs or destinations."""

from __future__ import annotations

import hashlib
from pathlib import Path

from orchestrator.contracts import Report, Task
from orchestrator.execution.attempt_heartbeat import AttemptLeaseLostError
from orchestrator.execution.git_bundle_utils import (
    _is_ancestor,
    _require_git,
    _run_git,
    _validate_sha,
)
from orchestrator.execution.merge_errors import (
    MergeConflictError,
    parse_conflicted_files,
)
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.memory.store import StateStore

_PROJECT = "refs/heads/codefury/project"
_SCOPES = {1: "manager", 2: "domain", 3: "epic"}


def _key(task_id: str) -> str:
    # IDs must never become revision syntax or ref commands.
    return hashlib.sha256(task_id.encode()).hexdigest()


def attempt_ref(task_id: str, attempt: int, fence: int) -> str:
    return f"refs/codefury/attempts/{_key(task_id)}/{attempt}-{fence}"


def integration_ref(task: Task) -> str:
    return f"refs/heads/codefury/{_SCOPES[task.level]}/{_key(task.id)}"


class RepositoryService:
    """Both Manager and Domain Lead publish passed reviews through this boundary."""

    def __init__(self, worktrees: WorktreeManager, store: StateStore) -> None:
        self.worktrees = worktrees
        self.store = store

    def publish(self, task_id: str, report: Report, attempt: int) -> None:
        if (
            task_id != report.task_id
            or not report.tests_passed
            or report.blockers
            or not report.commit_sha
        ):
            raise AttemptLeaseLostError(
                "publication requires a matching passing review"
            )
        guard = getattr(self.store, "publication_guard", None)
        if not callable(guard):
            if report.fencing_token is not None or hasattr(self.store, "claim_attempt"):
                raise AttemptLeaseLostError("missing durable publication guard")
            # SQLite runs have no distributed claims or shared refs.
            try:
                self.worktrees.merge(task_id, expected_sha=report.commit_sha)
            except RuntimeError:
                if self.store.get_task(task_id) is not None:
                    self.store.set_task_status(task_id, "failed")
                raise
            if self.store.get_task(task_id) is not None:
                self.store.set_task_status(task_id, "done")
            return

        error = None
        with guard(report, attempt) as task:
            if report.fencing_token is None:
                raise AttemptLeaseLostError("missing attempt fence")
            frozen = attempt_ref(task.id, attempt, report.fencing_token)
            git = _Publication(self.worktrees.repo_root)
            if task.status == "done":
                git.verify_published(
                    frozen, _validate_sha(report.commit_sha, "reviewed SHA")
                )
                return
            try:
                sha = _validate_sha(report.commit_sha, "reviewed SHA")
                worker = f"refs/heads/{self.worktrees.branch_name(task.id)}"
                git.pin(worker, frozen, sha)
                git.integrate(worker, frozen, sha, self._targets(task))
            except AttemptLeaseLostError:
                raise
            except RuntimeError as exc:
                error = exc
            # Update the status under the same lock as publication.
            self.store.set_task_status(task.id, "failed" if error else "done")
        if error is not None:
            raise error

    def _targets(self, task: Task) -> list[str]:
        targets = [_PROJECT]
        while task.parent_id:
            parent = self.store.get_task(task.parent_id)
            if parent is None:  # Standalone DAGs need no synthetic parent.
                break
            if parent.level <= task.level:
                raise RuntimeError("invalid task hierarchy")
            targets.append(integration_ref(parent))
            task = parent
        return targets


class _Publication:
    """Only called while the coordinator holds the completed task's fence."""

    def __init__(self, repo: Path) -> None:
        self.repo = repo

    def _git(self, *args: str, stdin: str | None = None) -> str:
        return _require_git(
            list(args), cwd=self.repo, action=args[0], stdin=stdin
        ).strip()

    def _tip(self, ref: str) -> str | None:
        if _run_git(["symbolic-ref", "-q", ref], cwd=self.repo).returncode == 0:
            raise RuntimeError(f"refusing symbolic publication ref {ref}")
        proc = _run_git(["rev-parse", "--verify", "--quiet", ref], cwd=self.repo)
        if proc.returncode == 1:
            return None
        if proc.returncode != 0:
            raise RuntimeError(f"cannot read {ref}")
        return _validate_sha(proc.stdout.strip(), "ref tip")

    def _transaction(self, commands: list[str]) -> None:
        self._git(
            "update-ref", "--no-deref", "--stdin", stdin="\n".join(commands) + "\n"
        )

    def pin(self, worker: str, frozen: str, sha: str) -> None:
        if self._tip(worker) != sha or self._git("cat-file", "-t", sha) != "commit":
            raise RuntimeError("worker branch changed after review")
        existing = self._tip(frozen)
        if existing is None:
            self._transaction([f"verify {worker} {sha}", f"create {frozen} {sha}"])
        elif existing != sha:
            raise RuntimeError("immutable attempt ref already points to another commit")

    def verify_published(self, frozen: str, sha: str) -> None:
        current = self._tip(_PROJECT)
        if (
            self._tip(frozen) != sha
            or not current
            or not _is_ancestor(self.repo, sha, current)
        ):
            raise AttemptLeaseLostError("completed publication does not match Git")

    def integrate(self, worker: str, frozen: str, sha: str, targets: list[str]) -> None:
        # Snapshot all expected tips BEFORE constructing the integration commit.
        branch = self._git("symbolic-ref", "HEAD")
        if not branch.startswith("refs/heads/") or branch.startswith(
            ("refs/heads/codefury/", "refs/heads/orchestrator/")
        ):
            raise RuntimeError("expected a dedicated integration checkout")
        base = self._tip(branch)
        if base is None:
            raise RuntimeError("missing integration base")
        before = {ref: self._tip(ref) for ref in targets}
        for ref, old in before.items():
            if old and not _is_ancestor(self.repo, old, base):
                raise RuntimeError(f"integration ref diverged: {ref}")
        candidate = self._candidate(base, sha)
        checkout = self._git("rev-parse", "--is-bare-repository") == "false"
        if checkout:
            if self._git("diff", "--cached", "--name-only", base):
                raise AttemptLeaseLostError(
                    "inspect integration index before publication"
                )
            self._git("read-tree", "--dry-run", "-u", "-m", base, candidate)
        commands = [
            f"verify {worker} {sha}",
            f"verify {frozen} {sha}",
            f"update {branch} {candidate} {base}",
        ]
        for ref, old in before.items():
            commands.append(
                f"update {ref} {candidate} {old}"
                if old
                else f"create {ref} {candidate}"
            )
        self._transaction(commands)
        if checkout and base != candidate:
            # Only materialize the winner. Never reset or force a dirty path.
            try:
                self._git("read-tree", "-u", "-m", base, candidate)
            except RuntimeError as exc:
                raise AttemptLeaseLostError(
                    "refs committed; inspect integration checkout before replay"
                ) from exc

    def _candidate(self, base: str, sha: str) -> str:
        if _is_ancestor(self.repo, sha, base):
            return base
        result = _run_git(["merge-tree", "--write-tree", base, sha], cwd=self.repo)
        if result.returncode == 1:
            raise MergeConflictError(
                "integration conflict", parse_conflicted_files(result.stdout)
            )
        if result.returncode:
            raise RuntimeError(f"cannot prepare merge: {result.stderr.strip()}")
        tree = _validate_sha(result.stdout.splitlines()[0], "merged tree")
        return self._git(
            "commit-tree", tree, "-p", base, "-p", sha, "-m", f"merge(worker): {sha}"
        )
