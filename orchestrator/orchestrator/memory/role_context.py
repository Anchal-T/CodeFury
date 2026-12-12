"""Opt-in context for the worker and the three planning seams."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Callable
from itertools import zip_longest
from pathlib import Path, PurePosixPath

from orchestrator.contracts import Report, Task
from orchestrator.execution.git_bundle_utils import _require_git, _validate_sha
from orchestrator.memory.context_ledger import ContextLedger
from orchestrator.memory.context_policy import LEVELS, Grant, Policy, Role, evidence
from orchestrator.memory.index_search import _words
from orchestrator.memory.repository_index import RepositoryIndex
from orchestrator.memory.vector import FastEmbedder

_LOG = logging.getLogger(__name__)


def load_context(
    dsn: str, forbidden: tuple[str, ...], *, domains_dir: Path | None = None
) -> RoleContext:
    """The operator, not a checkout's config.yaml, owns the grants."""
    path = Path(os.environ["CODEFURY_CONTEXT_POLICY"])
    if not path.is_absolute():
        raise ValueError("context policy path must be absolute")
    policy = Policy.model_validate_json(path.read_bytes())
    if path.resolve().is_relative_to(Path(policy.repo)):
        raise ValueError("store context grants outside the repository")
    if policy.semantic and os.getenv("ORCHESTRATOR_SEMANTIC") == "0":
        raise ValueError("semantic context disabled by ORCHESTRATOR_SEMANTIC=0")
    return RoleContext(dsn, policy, forbidden, domains_dir=domains_dir)


class RoleContext:
    def __init__(
        self, dsn: str, policy: Policy, forbidden: tuple[str, ...] = (),
        *, domains_dir: Path | None = None,
    ) -> None:
        self._policy = policy
        repo = Path(policy.repo)
        root = (repo / domains_dir).resolve() if domains_dir is not None else repo / "domains"
        # A runtime directory outside the checkout cannot be in the Git index.
        self._domains = (
            PurePosixPath(root.relative_to(repo).as_posix())
            if root.is_relative_to(repo) else PurePosixPath("domains")
        )
        self._forbidden = forbidden
        self._ledger = ContextLedger(dsn, policy.tenant, policy.repo)
        self._index = RepositoryIndex(
            dsn,
            tenant=policy.tenant,
            repo=Path(policy.repo),
            forbidden=forbidden,
            model=FastEmbedder() if policy.semantic else None,
            model_id=FastEmbedder.DEFAULT_MODEL_NAME if policy.semantic else None,
        )

    def observe(self, task: Task, repo_id: str, report: Report) -> None:
        """Register provenance at completion; only done tasks can be read back."""
        if (
            repo_id == self._policy.repo
            and task.level == 0
            and task.id == report.task_id
            and report.tests_passed
            and not report.blockers
            and report.commit_sha
            and report.fencing_token is not None
            and any(g.reports for g in self._policy.roles.values())
        ):
            self._ledger.bind(
                task, report, _validate_sha(report.commit_sha, "report SHA")
            )

    def published(self, root: Path, report: Report) -> None:
        """After publication, verify this exact proposal won the project ref.

        A later parallel merge may already have advanced it. In that case skip
        this receipt rather than attribute a report to the wrong commit.
        """
        if str(root.resolve()) != self._policy.repo or not any(
            g.reports for g in self._policy.roles.values()
        ):
            return
        parts = _require_git(
            [
                "--no-replace-objects",
                "rev-list",
                "--parents",
                "-1",
                "refs/heads/codefury/project",
            ],
            cwd=root,
            action="read published revision",
        ).split()
        if parts[0] == report.commit_sha or (
            len(parts) == 3 and parts[2] == report.commit_sha
        ):
            self._ledger.accept(report, _validate_sha(parts[0], "published revision"))

    def plan(
        self, role: Role, task: Task, repo_id: str, revision: Callable[[], str]
    ) -> str:
        try:
            return self.render(role, task, repo_id, revision())
        except Exception:  # noqa: BLE001 - optional providers must fail closed
            _LOG.warning("Omitting context without a planning revision")
            return ""

    def render(
        self,
        role: Role,
        task: Task,
        repo_id: str,
        revision: str,
        *,
        attempt: int | None = None,
    ) -> str:
        grant = self._policy.roles.get(role)
        if (
            repo_id != self._policy.repo
            or not grant
            or not grant.max_tokens
            or LEVELS[role] != task.level
            or (role == "worker" and not attempt)
        ):
            return ""
        try:
            revision = _validate_sha(revision, "context revision")

            def build() -> str:
                try:
                    items = self._items(task, role, grant, revision)
                    return evidence(role, revision, items, grant.max_tokens)
                except Exception:  # noqa: BLE001 - optional providers must fail closed
                    # Never substitute an old snapshot or unscoped local memory.
                    _LOG.warning("Omitting unavailable revision context for %s", role)
                    return ""

            if role != "worker":
                return build()
            identity = [
                self._policy.model_dump_json(),
                self._forbidden,
                str(self._domains),
                revision,
                task.id,
                task.domain,
                task.goal,
                task.deliverable,
                task.dependencies,
                attempt,
            ]
            digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
            return self._ledger.pin(digest, build)
        except Exception:  # noqa: BLE001 - optional providers must fail closed
            _LOG.warning("Omitting unavailable scoped context for %s", role)
            return ""

    def _items(self, task: Task, role: Role, grant: Grant, revision: str) -> list[dict]:
        def source(path: str) -> bool:
            return grant.allows(path) and path.endswith((".py", ".pyi"))

        def repo_map(path: str) -> bool:
            if not grant.allows(path):
                return False
            file = PurePosixPath(path)
            if file.name.lower() == "project_state.md":
                return role == "architect"
            if file.name.lower() != "repo_map.md":
                return False
            if role == "architect" or not file.is_relative_to(self._domains):
                return True
            relative = file.relative_to(self._domains)
            return len(relative.parts) == 2 and relative.parts[0] == task.domain

        def collect(kind: str, query: str, predicate) -> list[dict]:
            hits = self._index.search(
                revision,
                query,
                allow_path=predicate,
                limit=3,
                references=kind == "reference",
            )
            return [
                {
                    "kind": kind,
                    "path": h["path"],
                    "line": h["line"],
                    "blob": h["blob"],
                    "symbol": h["symbol"],
                    "text": h["text"] or h["symbol"],
                }
                for h in hits
                if h["revision"] == revision and predicate(h["path"])
            ]

        # Filter by grant *before* top-k, so denied hits cannot crowd out allowed ones.
        maps = collect("map", f"{task.goal} repo_map project_state", repo_map)
        symbols = []
        refs = []
        if role != "architect":
            symbols = collect("code", task.goal, source)
            if symbols and symbols[0]["symbol"] and role in ("worker", "manager"):
                name = symbols[0]["symbol"].split(".")[-1]
                refs = collect("reference", name, source)

        reports = []
        if grant.reports:
            for row in self._ledger.reports(task, revision):
                if row["task_id"] in task.dependencies or _words(task.goal) & _words(
                    row["goal"]
                ):
                    reports.append(
                        {
                            "kind": "report",
                            "task": row["task_id"],
                            "fence": row["fence"],
                            "tokens": row["tokens_used"],
                            "worker_commit": row["revision"],
                            "text": "Tests passed: " + row["goal"],
                        }
                    )

        groups = {
            "worker": [symbols[:1], refs[:2], reports[:2], maps[:1]],
            "manager": [reports, refs, symbols[:2], maps[:1]],
            "lead": [maps, reports, symbols[:1]],
            "architect": [maps, reports],
        }[role]
        result, seen = [], set()
        for turn in zip_longest(*groups):
            for item in turn:
                if item is None:
                    continue
                key = (item.get("path"), item.get("line"), item.get("fence"))
                if key not in seen:
                    result.append(item)
                    seen.add(key)
        return result
