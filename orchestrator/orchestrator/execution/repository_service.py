"""Trusted, local Git publication. Workers cannot supply refs or destinations."""

from __future__ import annotations

import hashlib
from collections.abc import Callable

from orchestrator.contracts import Report, Task
from orchestrator.execution.attempt_heartbeat import AttemptLeaseLostError
from orchestrator.execution.git_bundle_utils import (
    _is_ancestor,
    _require_git,
    _run_git,
    _validate_sha,
)
from orchestrator.execution.integration_gate import IntegrationGate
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

    def publish(
        self,
        task_id: str,
        report: Report,
        attempt: int,
        *,
        integration: IntegrationGate | None = None,
    ) -> None:
        if (
            task_id != report.task_id
            or not report.tests_passed
            or report.blockers
            or not report.commit_sha
        ):
            raise AttemptLeaseLostError(
                "publication requires a matching passing review"
            )
        make_queue = getattr(self.store, "merge_queue", None)
        if not callable(make_queue):
            if (
                report.fencing_token is not None
                or hasattr(self.store, "claim_attempt")
                or hasattr(self.store, "publication_guard")
            ):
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

        repo = self.worktrees.repo_root.resolve()
        if integration is None or integration.repo_root.resolve() != repo:
            raise AttemptLeaseLostError("missing coordinator integration gate")
        queue = make_queue()
        git = _Publication(integration, queue.check_connection)
        target = f"codefury.merge:{repo.as_uri()}#{git.target}"

        def apply(task: Task, approved: Report, number: int) -> None:
            if approved.fencing_token is None or approved.commit_sha is None:
                raise AttemptLeaseLostError("missing reviewed commit or fence")
            frozen = attempt_ref(task.id, number, approved.fencing_token)
            receipt = frozen.replace("/attempts/", "/published/")
            sha = _validate_sha(approved.commit_sha, "reviewed SHA")
            if git.recover(receipt, frozen, sha, completed=task.status == "done"):
                return
            worker = f"refs/heads/{self.worktrees.branch_name(task.id)}"
            git.pin(worker, frozen, sha)
            git.integrate(worker, frozen, sha, self._targets(task), receipt)

        queue.publish(target, integration.fingerprint(), report, attempt, apply)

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
    """Only writes while the coordinator holds the completed task's fence."""

    def __init__(
        self, gate: IntegrationGate, check_connection: Callable[[], None]
    ) -> None:
        self.repo = gate.repo_root.resolve()
        self.gate = gate
        self.check_connection = check_connection
        try:
            self.target = self.branch()
        except RuntimeError as exc:
            raise AttemptLeaseLostError("cannot identify integration branch") from exc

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

    def branch(self) -> str:
        branch = self._git("symbolic-ref", "HEAD")
        if not branch.startswith("refs/heads/") or branch.startswith(
            ("refs/heads/codefury/", "refs/heads/orchestrator/")
        ):
            raise RuntimeError("expected a dedicated integration checkout")
        return branch

    def recover(self, receipt: str, frozen: str, sha: str, *, completed: bool) -> bool:
        """Verify replay against both authorities, even after the SQL commit."""
        try:
            published = self._tip(receipt)
            if published is None:
                if not completed:
                    return False
                # Pre-queue decisions have a completed task and immutable
                # attempt, but not a publication receipt.
                published = sha
            tip = self._tip(self.target)
            project = self._tip(_PROJECT)
            if (
                not tip
                or not project
                or self.branch() != self.target
                or self._tip(frozen) != sha
                or not _is_ancestor(self.repo, sha, published)
                or not _is_ancestor(self.repo, published, tip)
                or not _is_ancestor(self.repo, published, project)
            ):
                raise RuntimeError("publication receipt does not match target")
            if completed:
                return True
            if self._git("rev-parse", "--is-bare-repository") == "false" and self._git(
                "diff", "--cached", "--name-only", tip
            ):
                # The process died between update-ref and read-tree. Only
                # complete this exact merge from its untouched parent index.
                parents = self._git("show", "-s", "--format=%P", published).split()
                if (
                    published != tip
                    or len(parents) != 2
                    or parents[1] != sha
                    or self._git("diff", "--cached", "--name-only", parents[0])
                ):
                    raise RuntimeError("index differs from publication base")
                self._git("read-tree", "--dry-run", "-u", "-m", parents[0], published)
                self._git("read-tree", "-u", "-m", parents[0], published)
        except RuntimeError as exc:
            raise AttemptLeaseLostError("inspect interrupted Git publication") from exc
        return True

    def integrate(
        self,
        worker: str,
        frozen: str,
        sha: str,
        targets: list[str],
        receipt: str,
    ) -> None:
        # Snapshot all expected tips only after acquiring this target's turn.
        base = self._tip(self.target)
        if base is None:
            raise RuntimeError("missing integration base")
        before = {ref: self._tip(ref) for ref in targets}
        for ref, old in before.items():
            if old and not _is_ancestor(self.repo, old, base):
                raise RuntimeError(f"integration ref diverged: {ref}")
        candidate = self._candidate(base, sha)
        self.gate.check_candidate(candidate)
        if self.branch() != self.target:
            raise AttemptLeaseLostError("integration checkout switched branches")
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
            f"create {receipt} {candidate}",
            f"update {self.target} {candidate} {base}",
        ]
        for ref, old in before.items():
            commands.append(
                f"update {ref} {candidate} {old}"
                if old
                else f"create {ref} {candidate}"
            )
        self.check_connection()
        try:
            self._transaction(commands)
        except RuntimeError as exc:
            # A lost Git acknowledgement is not proof the CAS failed.
            if self._tip(receipt) is not None:
                raise AttemptLeaseLostError("replay interrupted publication") from exc
            raise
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
