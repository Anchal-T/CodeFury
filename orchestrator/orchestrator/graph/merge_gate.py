"""Merge precondition shared by the Manager and the Domain Lead.

A merge may only proceed against the commit the review inspected. A passing
Report that never recorded that commit (for example one written before the
field existed) cannot prove which tip was reviewed, so it becomes a blocker
and routes through the normal retry or failure path instead of merging.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import ParamSpec, TypeVar

from orchestrator.contracts import CONFLICT_BLOCKER_PREFIX, Report

MISSING_REVIEWED_SHA_BLOCKER = (
    "reviewed commit SHA missing; cannot verify the branch tip before merge"
)


def require_reviewed_tip(report: Report) -> Report:
    """Return the report with a blocker added when a pass lacks its commit SHA."""
    if report.tests_passed and report.commit_sha is None:
        return report.model_copy(
            update={"blockers": [*report.blockers, MISSING_REVIEWED_SHA_BLOCKER]}
        )
    return report


def conflict_blocker(task_id: str, paths: list[str]) -> str:
    """Keep conflict routing identical across live and recovered decisions."""
    files = ", ".join(paths) or "unknown files"
    return f"{CONFLICT_BLOCKER_PREFIX} for {task_id}: files: {files}"


_P = ParamSpec("_P")
_Result = TypeVar("_Result")


async def run_review(
    state: object, review: Callable[_P, _Result], /, *args: _P.args, **kwargs: _P.kwargs
) -> _Result:
    """Await serialized publication without blocking other graphs on integration tests."""
    if callable(getattr(state, "merge_queue", None)):
        return await asyncio.to_thread(review, *args, **kwargs)
    # Local SQLite connections may be bound to the event-loop thread.
    return review(*args, **kwargs)
