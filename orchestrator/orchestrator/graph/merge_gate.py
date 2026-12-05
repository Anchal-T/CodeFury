"""Merge precondition shared by the Manager and the Domain Lead.

A merge may only proceed against the commit the review inspected. A passing
Report that never recorded that commit (for example one written before the
field existed) cannot prove which tip was reviewed, so it becomes a blocker
and routes through the normal retry or failure path instead of merging.
"""

from __future__ import annotations

from orchestrator.contracts import Report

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
