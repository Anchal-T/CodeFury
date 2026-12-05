"""Tests for the reviewed-tip merge precondition shared by Manager and Domain Lead."""

from orchestrator.contracts import Report
from orchestrator.graph.merge_gate import (
    MISSING_REVIEWED_SHA_BLOCKER,
    require_reviewed_tip,
)


def make_report(*, passed: bool, commit_sha: str | None, blockers: list[str] | None = None) -> Report:
    return Report(
        task_id="w-1",
        agent="worker:w-1",
        summary="s",
        commit_sha=commit_sha,
        tests_passed=passed,
        tokens_used=0,
        blockers=blockers or [],
    )


def test_passing_report_without_commit_sha_gains_blocker_and_keeps_others() -> None:
    report = make_report(passed=True, commit_sha=None, blockers=["critic: note"])
    gated = require_reviewed_tip(report)
    assert gated.blockers == ["critic: note", MISSING_REVIEWED_SHA_BLOCKER]


def test_passing_report_with_commit_sha_is_unchanged() -> None:
    report = make_report(passed=True, commit_sha="a" * 40)
    assert require_reviewed_tip(report) is report


def test_failing_report_without_commit_sha_is_unchanged() -> None:
    report = make_report(passed=False, commit_sha=None, blockers=["tests failed"])
    assert require_reviewed_tip(report) is report
