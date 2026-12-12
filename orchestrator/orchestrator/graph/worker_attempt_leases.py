"""Claim durable task attempts and publish only under the current lease."""

from __future__ import annotations

import logging
from collections.abc import Callable
from uuid import uuid4

from orchestrator.contracts import Report, Task
from orchestrator.execution.attempt_heartbeat import (
    AttemptAlreadyClaimedError,
    AttemptLeaseLostError,
)
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.memory.store import StateStore

_LOGGER = logging.getLogger(__name__)


def ensure_task_persisted(store: StateStore, task: Task) -> None:
    """Persist a fresh task so its first attempt can be claimed.

    PostgreSQL claims require an existing task row. An already-persisted
    row is left untouched: saving the local copy could overwrite the
    status another owner has since published.
    """
    get_task = getattr(store, "get_task", None)
    if callable(get_task) and get_task(task.id) is not None:
        return
    store.save_task(task)


def claim_attempt(
    store: StateStore, task_id: str, attempt: int, *, lease_seconds: int
) -> object | None:
    claim = getattr(store, "claim_attempt", None)
    heartbeat = getattr(store, "heartbeat_attempt", None)
    complete = getattr(store, "complete_attempt", None)
    if not all(callable(method) for method in (claim, heartbeat, complete)):
        return None
    lease = claim(task_id, attempt, uuid4().hex, lease_seconds=lease_seconds)
    if lease is None:
        raise AttemptAlreadyClaimedError(
            f"task {task_id!r} attempt {attempt} is already leased"
        )
    return lease


def persist_attempt_report(
    store: StateStore,
    task: Task,
    report: Report,
    task_status: str,
    lease: object | None,
) -> None:
    if lease is not None:
        complete = getattr(store, "complete_attempt")
        if not complete(lease, report, task_status):
            raise AttemptLeaseLostError(
                f"task {task.id!r} attempt could not publish after lease loss"
            )
    else:
        store.save_report(report)
        task.status = task_status
        store.save_task(task)
        return
    task.status = task_status


def best_effort_side_effect(task_id: str, name: str, action: Callable[[], None]) -> None:
    """Keep post-publication telemetry and indexing from changing task outcome."""
    try:
        action()
    except Exception:
        _LOGGER.exception("post-completion %s failed for task %s", name, task_id)


def record_publication(
    store: StateStore, worktrees: WorktreeManager, report: Report
) -> None:
    """Indexing side effects never change a successful review."""
    shared = getattr(store, "role_context", None)
    if shared is not None:
        best_effort_side_effect(
            report.task_id,
            "context receipt",
            lambda: shared.published(worktrees.repo_root, report),
        )
