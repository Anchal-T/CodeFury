"""Level 0 LangGraph node: wraps the Worker pipeline in an async, concurrency-capped node.

The node's state is the Send payload (task, attempt, feedback). The blocking
pipeline runs in a thread, and a shared semaphore caps worker concurrency.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from orchestrator.contracts import Task
from orchestrator.execution.executor import Executor
from orchestrator.execution.tests_runner import TEST_TIMEOUT_S
from orchestrator.governance.budget import BudgetTracker
from orchestrator.graph.worker import run_worker_task
from orchestrator.graph.worker_attempts import WorkerAttemptRegistry
from orchestrator.memory.store import StateStore

if TYPE_CHECKING:
    from orchestrator.config import CriticConfig
    from orchestrator.logging_setup import RunLogger
    from orchestrator.memory.knowledge_docs import KnowledgeDocs
    from orchestrator.memory.vector import VectorMemory


def make_worker_node(
    *,
    store: StateStore,
    executor: Executor,
    repo_id: str,
    base_sha_provider: Callable[[], str],
    worker_timeout_s: float,
    test_command: list[str],
    max_workers: int = 3,
    tests_timeout: float = TEST_TIMEOUT_S,
    semaphore: asyncio.Semaphore | None = None,
    knowledge: KnowledgeDocs | None = None,
    domains_dir: Path | None = None,
    budget: BudgetTracker | None = None,
    runlog: "RunLogger | None" = None,
    memory: "VectorMemory | None" = None,
    critic: "CriticConfig | None" = None,
    attempt_registry: WorkerAttemptRegistry | None = None,
):
    """Build the async LangGraph worker node with a concurrency cap.

    The node's state input is the Send payload: ``task`` (serialized Task),
    ``attempt`` (1-based dispatch count), and ``feedback`` (Phase 10: the
    previous attempt's feedback block on retries, "" on first dispatch).

    The semaphore enforces config concurrency.max_workers (plan §4): never
    more worker subprocesses than the budget allows, real parallelism below
    it. Pass an injected ``semaphore`` to share one cap across graphs (the
    Domain Lead reuses the manager graph's cap so the global worker budget
    holds). The blocking pipeline runs in a thread so one implementation
    serves both the CLI and the graph.

    ``knowledge`` + ``domains_dir`` wire Tier-1 memory through the level
    (plan §9 Phase 5): the node prepends the latest
    domains/<domain>/repo_map.md section to every worker prompt.

    ``budget`` (Phase 6) gates every dispatch at the pipeline choke point:
    an exhausted level budget yields an instant blocker Report instead of a
    spawned worker. ``runlog`` receives task_start/task_end events;
    ``memory`` indexes each report summary into Tier-3 semantic search.
    """
    if max_workers < 1:
        raise ValueError(
            f"max_workers must be >= 1, got {max_workers} (0 would deadlock)"
        )
    sem = semaphore if semaphore is not None else asyncio.Semaphore(max_workers)
    attempts = attempt_registry or WorkerAttemptRegistry()

    def _context_for(task: Task) -> str:
        if knowledge is None or domains_dir is None or not task.domain:
            return ""
        return knowledge.read_latest(domains_dir / task.domain / "repo_map.md")

    async def node(state: dict) -> dict:
        task = Task.model_validate(state["task"])
        attempt = int(state.get("attempt", 1))
        knowledge_context = _context_for(task)
        feedback = str(state.get("feedback", ""))
        async with sem:
            report = await asyncio.to_thread(
                run_worker_task,
                task,
                store=store,
                executor=executor,
                repo_id=repo_id,
                base_sha_provider=base_sha_provider,
                worker_timeout_s=worker_timeout_s,
                test_command=test_command,
                attempt=attempt,
                tests_timeout=tests_timeout,
                knowledge_context=knowledge_context,
                feedback=feedback,
                budget=budget,
                runlog=runlog,
                memory=memory,
                critic=critic,
                attempt_registry=attempts,
            )
        return {
            "reports": [report.model_dump()],
            "attempts": {task.id: attempt},
            "dispatched": [task.id],
        }

    return node
