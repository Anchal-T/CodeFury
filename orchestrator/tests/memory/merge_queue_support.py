"""Real local Git proposals backed by independent PostgreSQL review sessions."""

import os
import subprocess
from uuid import uuid4

from orchestrator.contracts import Report, Task
from orchestrator.execution.integration_gate import IntegrationGate
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.governance.retry_policy import RetryPolicy
from orchestrator.graph.manager import review_single_report
from orchestrator.memory.postgres_store import PostgresStateStore

DSN = os.environ.get("TEST_POSTGRES_DSN")


def git(repo, *args, data=None):
    return subprocess.run(
        ["git", *args], cwd=repo, input=data, text=True, capture_output=True, check=True
    ).stdout.strip()


class Project:
    def __init__(self, root, git_init, python_bin, store):
        self.repo = root / "repo"
        git_init(self.repo)
        git(self.repo, "commit", "--allow-empty", "-m", "base")
        self.base = git(self.repo, "rev-parse", "HEAD")
        self.store = store
        self.worktrees = WorktreeManager(self.repo, root / "workers")
        self.gate = IntegrationGate(self.repo, [python_bin, "-c", "pass"], 20)

    def submit(self, filename, value, *, task=None, base=None):
        task = task or Task(
            id=uuid4().hex,
            parent_id=None,
            level=0,
            goal="change",
            deliverable=filename,
            status="pending",
        )
        self.store.save_task(task)
        blob = git(self.repo, "hash-object", "-w", "--stdin", data=value)
        tree = git(self.repo, "mktree", data=f"100644 blob {blob}\t{filename}\n")
        sha = git(self.repo, "commit-tree", tree, "-p", base or self.base, "-m", value)
        branch = "refs/heads/" + self.worktrees.branch_name(task.id)
        git(self.repo, "update-ref", branch, sha)
        lease = self.store.claim_attempt(task.id, 1, "coordinator")
        report = Report(
            task_id=task.id,
            agent="worker",
            summary="passed",
            tests_passed=True,
            tokens_used=0,
            commit_sha=sha,
            fencing_token=lease.fencing_token,
        )
        assert self.store.complete_attempt(lease, report, "review")
        return report

    def review(self, report):
        with PostgresStateStore(DSN) as state:
            return review_single_report(
                task=state.get_task(report.task_id),
                report=report,
                attempt=1,
                worktrees=self.worktrees,
                store=state,
                integration=self.gate,
                retry_policy=RetryPolicy(max_worker_retries=1),
            )

    def status(self, report):
        row = (
            self.store.connection()
            .execute(
                "SELECT outcome FROM merge_queue WHERE fencing_token=%s",
                (report.fencing_token,),
            )
            .fetchone()
        )
        return row and row["outcome"]

    def tip(self, ref="HEAD"):
        return git(self.repo, "rev-parse", ref)
