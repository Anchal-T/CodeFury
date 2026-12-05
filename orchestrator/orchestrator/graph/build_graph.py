"""Wires Manager ↔ Worker into one StateGraph (plan §3.1, §9 Phase 2).

The Manager decomposes its task, fans workers out via LangGraph ``Send``
(parallel branches sharing one semaphore-capped worker node), reviews the
reports, merges passing branches, retries failures within hard caps, and
terminates when everything is merged or failed.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.types import Send

from orchestrator.contracts import Report, Task
from orchestrator.execution.executor import Executor
from orchestrator.execution.tests_runner import TEST_TIMEOUT_S
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.governance.budget import BudgetTracker
from orchestrator.governance.retry_policy import RetryPolicy
from orchestrator.graph.decompose import Decomposer
from orchestrator.graph.manager import ReviewDecision, finalize_parent, review_reports
from orchestrator.graph.state import OrchestratorState
from orchestrator.graph.worker_node import make_worker_node
from orchestrator.graph.worker_attempts import WorkerAttemptRegistry
from orchestrator.memory.store import StateStore

if TYPE_CHECKING:
    from orchestrator.config import CriticConfig
    from orchestrator.logging_setup import RunLogger


def build_graph(
    *,
    store: StateStore,
    worktrees: WorktreeManager,
    executor: Executor,
    repo_id: str,
    base_sha_provider: Callable[[], str],
    worker_timeout_s: float,
    decomposer: Decomposer,
    retry_policy: RetryPolicy,
    test_command: list[str],
    max_workers: int = 3,
    tests_timeout: float = TEST_TIMEOUT_S,
    worker_semaphore=None,
    knowledge=None,
    domains_dir=None,
    budget: BudgetTracker | None = None,
    runlog: "RunLogger | None" = None,
    memory=None,
    critic: "CriticConfig | None" = None,
    review_resolver: Callable[[str, int, bool], None] | None = None,
    attempt_registry: WorkerAttemptRegistry | None = None,
):
    """Assemble and compile the Manager/Worker StateGraph with injected deps.

    ``worker_semaphore`` lets a caller share one concurrency cap across
    graphs (the Domain Lead passes its own so the global worker budget holds).
    ``knowledge`` + ``domains_dir`` wire Tier-1 memory into worker prompts
    (Phase 5). ``budget`` gates dispatch when a level's tokens are exhausted;
    ``runlog`` receives merge/retry/report/task events (Phase 6); ``critic``
    (Phase 11) enables the deterministic report critic and its strict policy.
    """
    worker = make_worker_node(
        store=store,
        executor=executor,
        repo_id=repo_id,
        base_sha_provider=base_sha_provider,
        worker_timeout_s=worker_timeout_s,
        test_command=test_command,
        max_workers=max_workers,
        tests_timeout=tests_timeout,
        semaphore=worker_semaphore,
        knowledge=knowledge,
        domains_dir=domains_dir,
        budget=budget,
        runlog=runlog,
        memory=memory,
        critic=critic,
        attempt_registry=attempt_registry,
    )

    def _result(
        parent: Task, merged: list[str], blockers: list[str], attempts: dict
    ) -> dict:
        """One structured summary per finished manager — the Phase 3 nesting
        contract a Domain Lead consumes to attribute outcomes per manager."""
        return {
            "task_id": parent.id,
            "final_status": parent.status,
            "merged": list(merged),
            "blockers": list(blockers),
            "attempts": dict(attempts),
        }

    async def manager(state: OrchestratorState) -> dict:
        parent = Task.model_validate(state["manager_task"])

        # Plan mode: decompose once, persist, and hand routing to dispatch().
        if not state.get("worker_tasks"):
            parent.status = "in_progress"
            store.save_task(parent)
            children = decomposer.decompose(parent)
            if not children:
                decision = ReviewDecision(
                    blockers=["manager produced no sub-tasks"], all_done=True
                )
                finalize_parent(
                    parent=parent,
                    decision=decision,
                    reports=[],
                    store=store,
                    repo_root=worktrees.repo_root,
                    test_command=test_command,
                    runlog=runlog,
                )
                return {
                    "final_status": parent.status,
                    "blockers": decision.blockers,
                    "merged": [],
                    "retrying": [],
                    "manager_results": [_result(parent, [], decision.blockers, {})],
                }
            for child in children:
                store.save_task(child)
            return {
                "worker_tasks": [child.model_dump() for child in children],
                "retrying": [],
            }

        # Review mode: act on the latest report per worker task.
        reports = [Report.model_validate(r) for r in state.get("reports", [])]
        tasks = [Task.model_validate(t) for t in state["worker_tasks"]]
        decision = review_reports(
            reports=reports,
            worker_tasks=tasks,
            attempts=dict(state.get("attempts", {})),
            worktrees=worktrees,
            retry_policy=retry_policy,
            store=store,
            runlog=runlog,
            critic=critic,
            review_resolver=review_resolver,
        )
        update: dict = {
            "merged": decision.merged,
            "blockers": decision.blockers,
            "retrying": decision.retry,
        }
        if decision.all_done:
            finalize_parent(
                parent=parent,
                decision=decision,
                reports=reports,
                store=store,
                repo_root=worktrees.repo_root,
                test_command=test_command,
                runlog=runlog,
            )
            update["final_status"] = parent.status
            update["manager_results"] = [
                _result(
                    parent,
                    decision.merged,
                    decision.blockers,
                    state.get("attempts", {}),
                )
            ]
        return update

    def dispatch(state: OrchestratorState):
        """Route manager output: Send retries/new tasks to workers, else END."""
        if state.get("final_status"):
            return END
        retrying = state.get("retrying") or []
        if retrying:
            batch = retrying
        else:
            already_dispatched = set(state.get("dispatched", []))
            batch = [
                t
                for t in state.get("worker_tasks", [])
                if t["id"] not in already_dispatched
            ]
        if not batch:
            return END
        attempts = state.get("attempts", {})
        return [
            Send(
                "worker",
                {
                    "task": task,
                    "attempt": attempts.get(task["id"], 0) + 1,
                    "feedback": task.get("feedback", ""),
                },
            )
            for task in batch
        ]

    builder = StateGraph(OrchestratorState)
    builder.add_node("manager", manager)
    builder.add_node("worker", worker)
    builder.add_edge(START, "manager")
    builder.add_conditional_edges("manager", dispatch, ["worker", END])
    builder.add_edge("worker", "manager")
    return builder.compile()
