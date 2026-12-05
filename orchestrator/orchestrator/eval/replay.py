"""The eval replayer (Phase 12): re-dispatches level-0 tasks from a past run
through the *current* pipeline — current prompts, harness, knowledge, critic —
into an isolated eval workspace.

Replays never merge branches and never touch the source run's databases or
worker branches: eval worktrees live in their own directory and their git
branches are namespaced (``orchestrator/eval-<task id>``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from orchestrator.contracts import Report, Task
from orchestrator.execution.executor import Executor
from orchestrator.execution.tests_runner import TEST_TIMEOUT_S
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.graph.worker import run_worker_task
from orchestrator.memory.knowledge_docs import KnowledgeDocs
from orchestrator.memory.store import StateStore

if TYPE_CHECKING:
    from orchestrator.config import CriticConfig

logger = logging.getLogger(__name__)


@dataclass
class ReplayResult:
    """Outcome of replaying one source task."""

    task_id: str
    report: Report | None = None
    error: str | None = None


class EvalRunner:
    """Replays selected tasks through the current pipeline."""

    def __init__(
        self,
        *,
        store: StateStore,
        worktrees: WorktreeManager,
        executor: Executor,
        repo_id: str,
        worker_timeout_s: float,
        review_resolver: Callable[[str, int, bool], None],
        test_command: list[str],
        tests_timeout: float = TEST_TIMEOUT_S,
        knowledge: KnowledgeDocs | None = None,
        domains_dir: Path | None = None,
        critic: "CriticConfig | None" = None,
        keep_worktrees: bool = False,
    ) -> None:
        self.store = store
        self.worktrees = worktrees
        self.executor = executor
        self.repo_id = repo_id
        self.worker_timeout_s = worker_timeout_s
        self.review_resolver = review_resolver
        self.test_command = test_command
        self.tests_timeout = tests_timeout
        self.knowledge = knowledge
        self.domains_dir = domains_dir
        self.critic = critic
        self.keep_worktrees = keep_worktrees

    def run(self, tasks: list[Task]) -> list[ReplayResult]:
        """Replay each task sequentially; one bad replay never stops the rest."""
        return [self._replay_one(task) for task in tasks]

    def _replay_one(self, source_task: Task) -> ReplayResult:
        task = source_task.model_copy(update={"status": "pending"})
        # Assume a leftover until proven absent: if the check itself fails, the
        # workspace is kept rather than deleted.
        leftover = True
        try:
            leftover = self.worktrees.workspace_exists(task.id)
            report = run_worker_task(
                task,
                store=self.store,
                executor=self.executor,
                repo_id=self.repo_id,
                base_sha_provider=self.worktrees.head_sha,
                worker_timeout_s=self.worker_timeout_s,
                test_command=self.test_command,
                tests_timeout=self.tests_timeout,
                knowledge_context=self._context_for(task),
                critic=self.critic,
            )
        except Exception as exc:  # noqa: BLE001 — a replay crash is data, not a stop
            return ReplayResult(
                task_id=source_task.id, error=f"pipeline crashed: {exc!r}"
            )
        finally:
            try:
                self.review_resolver(task.id, 1, False)
            finally:
                if leftover:
                    # Not ours: the executor refused it as unowned. Leave the
                    # files and branch for the operator to inspect.
                    logger.warning(
                        "Kept pre-existing eval workspace for %s; remove it manually",
                        task.id,
                    )
                elif not self.keep_worktrees:
                    try:
                        self.worktrees.remove(task.id)
                    except (OSError, RuntimeError) as exc:
                        logger.warning(
                            "Could not remove eval worktree for %s (%s)", task.id, exc
                        )
        return ReplayResult(task_id=source_task.id, report=report)

    def _context_for(self, task: Task) -> str:
        if self.knowledge is None or self.domains_dir is None or not task.domain:
            return ""
        return self.knowledge.read_latest(
            self.domains_dir / task.domain / "repo_map.md"
        )
