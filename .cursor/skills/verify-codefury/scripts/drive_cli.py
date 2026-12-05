#!/usr/bin/env python3
"""Drive CodeFury CLI journeys in disposable Git repositories."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from verification_fixture import VerificationFixture, require_success


def _check(checks: dict[str, bool], name: str, passed: bool) -> None:
    checks[name] = bool(passed)
    if not passed:
        raise RuntimeError(f"verification check failed: {name}")


def _drive(
    fixture: VerificationFixture, scenario: str, checks: dict[str, bool]
) -> None:
    assert fixture.repo is not None and fixture.instance is not None
    task_id = {
        "run": "verification-run",
        "manage": "verification-manager",
        "lead": "verification-lead",
        "epic": "verification-epic",
        "eval": "verification-run",
    }[scenario]

    if scenario == "run":
        result = fixture.cli(
            "run",
            "--goal",
            "Write a verifiable proof file.",
            "--deliverable",
            "A committed proof file passes the configured test command.",
            "--task-id",
            task_id,
        )
        require_success(result)
        _check(checks, "run_report_tests_passed", "tests_passed: True" in result.stdout)
    elif scenario == "manage":
        result = fixture.cli(
            "manage",
            "--goal",
            "Coordinate one verifiable worker task.",
            "--sub-goal",
            "Write a verifiable proof file.",
            "--task-id",
            task_id,
        )
        require_success(result)
        _check(checks, "manager_reports_review", "final=review" in result.stdout)
    elif scenario == "lead":
        result = fixture.cli(
            "lead",
            "--goal",
            "Coordinate one verification manager.",
            "--manager-goal",
            "Write a verifiable proof file.",
            "--domain",
            "verification",
            "--task-id",
            task_id,
        )
        require_success(result)
        _check(checks, "lead_reports_review", "outcome=review" in result.stdout)
    elif scenario == "epic":
        planned = fixture.cli(
            "start",
            "--epic",
            "Create a verifiable proof file.",
            "--domain-goal",
            "Write a proof file:verification",
            "--task-id",
            task_id,
        )
        require_success(planned)
        lead_id_match = re.search(r"\[pending_approval\]\s+(\S+)", planned.stdout)
        if lead_id_match is None:
            raise RuntimeError("epic plan did not print a pending approval task ID")
        lead_id = lead_id_match.group(1)
        require_success(fixture.cli("approve", lead_id))
        resumed = fixture.cli("start")
        require_success(resumed)
        _check(checks, "epic_resume_reports_done", "final=done" in resumed.stdout)
    elif scenario == "eval":
        require_success(
            fixture.cli(
                "run",
                "--goal",
                "Create an evaluation source task.",
                "--task-id",
                task_id,
            )
        )
        source_db = fixture.instance / "data" / "orchestrator.db"
        source_hash_before = hashlib.sha256(source_db.read_bytes()).hexdigest()
        report_path = fixture.instance / "evaluation.json"
        evaluation = fixture.cli(
            "eval",
            "--from-db",
            str(source_db),
            "--repo",
            str(fixture.repo),
            "--task",
            task_id,
            "--out",
            str(report_path),
        )
        require_success(evaluation)
        source_hash_after = hashlib.sha256(source_db.read_bytes()).hexdigest()
        _check(
            checks,
            "eval_source_database_unchanged",
            source_hash_before == source_hash_after,
        )
        _check(checks, "eval_json_report_written", report_path.is_file())
        _check(
            checks,
            "eval_database_written",
            (fixture.instance / "data" / "eval.db").is_file(),
        )
        report_text = report_path.read_text(encoding="utf-8")
        _check(checks, "eval_json_contains_task", task_id in report_text)
        eval_row = next(
            (
                line.split()
                for line in evaluation.stdout.splitlines()
                if line.split()[:1] == [task_id]
            ),
            [],
        )
        _check(
            checks,
            "eval_reports_task_passed",
            eval_row[:3] == [task_id, "pass", "pass"],
        )
    else:
        raise ValueError(f"unknown scenario: {scenario}")

    status = fixture.cli("status")
    require_success(status)
    expected_status = "done" if scenario == "epic" else "review"
    _check(
        checks,
        "status_shows_expected_state",
        f"{task_id} [{expected_status}]" in status.stdout,
    )
    _check(checks, "status_shows_token_usage", "(137 tok)" in status.stdout)

    logs = fixture.cli("logs")
    require_success(logs)
    _check(
        checks,
        "logs_show_worker_lifecycle",
        "task_start" in logs.stdout and "task_end" in logs.stdout,
    )

    if scenario == "eval":
        eval_ref = f"refs/heads/orchestrator/eval-{task_id}"
        removed_branch = fixture.git("show-ref", "--verify", eval_ref)
        _check(checks, "eval_worktree_branch_cleaned", removed_branch.returncode != 0)
    else:
        ref = (
            f"refs/heads/orchestrator/worker-{task_id}" if scenario == "run" else "HEAD"
        )
        committed_file = fixture.git("show", f"{ref}:verification-proof.txt")
        _check(
            checks,
            "proof_file_committed_or_merged",
            committed_file.returncode == 0
            and "verification proof" in committed_file.stdout.lower(),
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=("run", "manage", "lead", "epic", "eval"))
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[4]
    evidence_root = Path(tempfile.gettempdir()) / "codefury-verification" / "evidence"
    evidence_root.mkdir(parents=True, exist_ok=True)
    evidence_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    )
    evidence_path = evidence_root / f"{args.scenario}-{evidence_id}.json"
    fixture = VerificationFixture(project_root, args.scenario)
    checks: dict[str, bool] = {}
    failure: str | None = None
    evidence_survived = False

    try:
        fixture.open()
        _drive(fixture, args.scenario, checks)
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    finally:
        scratch_removed = fixture.close()
        checks["scratch_repo_removed"] = scratch_removed
        evidence = {
            "application": "CodeFury",
            "scenario": args.scenario,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "project_root": str(project_root),
            "scratch_repo_removed": scratch_removed,
            "checks": checks,
            "failure": failure,
            "commands": [asdict(command) for command in fixture.commands],
        }
        evidence_path.write_text(
            json.dumps(evidence, indent=2) + "\n", encoding="utf-8"
        )
        evidence_survived = evidence_path.is_file()
        print(f"Scenario: {args.scenario}")
        print(f"Evidence: {evidence_path}")
        print(f"Scratch repository removed: {scratch_removed}")
        print(f"Evidence still exists after cleanup: {evidence_survived}")
        print("Checks: " + json.dumps(checks, sort_keys=True))
        if failure:
            print(f"Failure: {failure}", file=sys.stderr)

    return 0 if failure is None and all(checks.values()) and evidence_survived else 1


if __name__ == "__main__":
    raise SystemExit(main())
