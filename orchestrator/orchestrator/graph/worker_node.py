"""Level 0 LangGraph node: wraps the Worker pipeline in an async, concurrency-capped node.

The node's state is the Send payload (task, attempt, feedback). The blocking
pipeline runs in a thread, and a shared semaphore caps worker concurrency.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from orchestrator.contracts import Report, Task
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


class WorkerAttemptRunner(Protocol):
    """Async callable running one worker attempt and returning its Report."""

    async def __call__(
        self,
        task: Task,
        *,
        attempt: int = 1,
        feedback: str = "",
        base_sha: str | None = None,
    ) -> Report: ...


def make_worker_runner(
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
) -> WorkerAttemptRunner:
    """Build the async worker-attempt runner with a concurrency cap.

    Same configuration as :func:`make_worker_node`; the returned callable
    acquires the shared semaphore and runs the blocking pipeline in a thread.
    ``knowledge`` + ``domains_dir`` prepend the latest
    domains/<domain>/repo_map.md section to every worker prompt, ``budget``
    gates every dispatch, ``runlog`` receives task_start/task_end events,
    and ``memory`` indexes each report summary.

    ``base_sha`` pins the attempt's base commit when given; ``None`` falls
    back to ``base_sha_provider()`` inside the pipeline.
    """
    if max_workers < 1:
        raise ValueError(
            f"max_workers must be >= 1, got {max_workers} (0 would deadlock)"
        )
    sem = semaphore if semaphore is not None else asyncio.Semaphore(max_workers)
    attempts = attempt_registry or WorkerAttemptRegistry()

    def _context_for(task: Task) -> str:
        if getattr(store, "role_context", None) is not None:
            return ""  # The worker resolves the exact base before reading context.
        if knowledge is None or domains_dir is None or not task.domain:
            return ""
        return knowledge.read_latest(domains_dir / task.domain / "repo_map.md")

    async def run_attempt(
        task: Task,
        *,
        attempt: int = 1,
        feedback: str = "",
        base_sha: str | None = None,
    ) -> Report:
        knowledge_context = _context_for(task)
        async with sem:
            return await asyncio.to_thread(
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
                base_sha=base_sha,
            )

    return run_attempt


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
    run_attempt = make_worker_runner(
        store=store,
        executor=executor,
        repo_id=repo_id,
        base_sha_provider=base_sha_provider,
        worker_timeout_s=worker_timeout_s,
        test_command=test_command,
        max_workers=max_workers,
        tests_timeout=tests_timeout,
        semaphore=semaphore,
        knowledge=knowledge,
        domains_dir=domains_dir,
        budget=budget,
        runlog=runlog,
        memory=memory,
        critic=critic,
        attempt_registry=attempt_registry,
    )

    async def node(state: dict) -> dict:
        task = Task.model_validate(state["task"])
        attempt = int(state.get("attempt", 1))
        report = await run_attempt(
            task,
            attempt=attempt,
            feedback=str(state.get("feedback", "")),
            base_sha=state.get("base_sha"),
        )
        return {
            "reports": [report.model_dump()],
            "attempts": {task.id: attempt},
            "dispatched": [task.id],
        }

    return node
