"""Real Git and PostgreSQL: only authoritative reviews may publish exact tips."""

import os
import subprocess
from uuid import uuid4

import pytest

from orchestrator.contracts import Report, Task
from orchestrator.execution import repository_service as service
from orchestrator.execution.attempt_heartbeat import AttemptLeaseLostError
from orchestrator.execution.git_bundle import GitBundleError, import_git_bundle
from orchestrator.execution.integration_gate import IntegrationGate
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.governance.retry_policy import RetryPolicy
from orchestrator.graph.domain_lead import lead_review
from orchestrator.graph.manager import review_single_report
from orchestrator.memory.postgres_store import PostgresStateStore


def git(repo, *args):
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path, git_init):
    seed = tmp_path / "seed"
    git_init(seed)
    git(seed, "commit", "--allow-empty", "-m", "base")
    bare = tmp_path / "coordinator.git"
    git(seed, "clone", "--bare", "--no-hardlinks", str(seed), str(bare))
    git(bare, "config", "user.name", "Coordinator")
    git(bare, "config", "user.email", "test@example.com")
    return bare


@pytest.mark.parametrize(
    "branch", ["main", "codefury/project", "orchestrator/worker-a/b"]
)
def test_import_cannot_target_integration_refs(repo, branch):
    sha = git(repo, "rev-parse", "HEAD")
    with pytest.raises(GitBundleError, match="isolated worker"):
        import_git_bundle(repo, None, branch=branch, base_sha=sha, expected_sha=sha)
    assert not git(repo, "for-each-ref", "refs/heads/codefury/")


def test_symbolic_worker_branch_cannot_redirect_an_import(repo):
    sha = git(repo, "rev-parse", "HEAD")
    git(repo, "symbolic-ref", "refs/heads/orchestrator/worker-x", "refs/heads/main")
    with pytest.raises(GitBundleError, match="symbolic"):
        import_git_bundle(
            repo, None, branch="orchestrator/worker-x", base_sha=sha, expected_sha=sha
        )
    assert git(repo, "rev-parse", "HEAD") == sha


class Review:
    def __init__(self, repo, state, python_bin):
        self.repo = repo
        self.gate = IntegrationGate(repo, [python_bin, "-c", "pass"])
        self.state = state
        self.worktrees = WorktreeManager(repo, repo.parent / "workers")
        self.base = git(repo, "rev-parse", "HEAD")
        self.sha = git(
            repo, "commit-tree", "HEAD^{tree}", "-p", self.base, "-m", "reviewed"
        )
        self.tasks = []
        parent_id = None
        for level in (3, 2, 1, 0):
            task = Task(
                id=f"scope / {level}\n{uuid4().hex}",
                parent_id=parent_id,
                level=level,
                goal="test",
                deliverable="test",
                status="pending",
            )
            state.save_task(task)
            self.tasks.append(task)
            parent_id = task.id
        self.task = self.tasks[-1]
        self.branch = "refs/heads/" + self.worktrees.branch_name(self.task.id)
        git(repo, "update-ref", self.branch, self.sha)
        self.lease = state.claim_attempt(self.task.id, 1, "coordinator")
        self.frozen = service.attempt_ref(self.task.id, 1, self.lease.fencing_token)
        self.report = Report(
            task_id=self.task.id,
            agent="worker",
            summary="passed",
            commit_sha=self.sha,
            tests_passed=True,
            tokens_used=0,
            fencing_token=self.lease.fencing_token,
        )
        assert state.complete_attempt(self.lease, self.report, "review")
        self.resolved = []

    def review(self, report=None, attempt=1):
        return review_single_report(
            task=self.task,
            report=report or self.report,
            attempt=attempt,
            worktrees=self.worktrees,
            retry_policy=RetryPolicy(max_worker_retries=1),
            store=self.state,
            integration=self.gate,
            review_resolver=lambda *args: self.resolved.append(args),
        )

    def tip(self, ref):
        return git(self.repo, "rev-parse", ref)


@pytest.fixture
def case(repo, python_bin):
    dsn = os.environ.get("TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("TEST_POSTGRES_DSN is not configured")
    pytest.importorskip("psycopg")
    with PostgresStateStore(dsn) as state:
        state.init_schema()
        yield Review(repo, state, python_bin)


def test_publish_exact_tip_and_hierarchy_then_replay_after_restart(case):
    assert case.review().status == "merged"
    assert case.tip(case.frozen) == case.sha
    assert case.tip("HEAD^1") == case.base
    assert case.tip("HEAD^2") == case.sha
    merged = case.tip("HEAD")
    assert case.tip("refs/heads/codefury/project") == merged
    for task in case.tasks[:-1]:
        assert case.tip(service.integration_ref(task)) == merged
    case.state.close()
    git(case.repo, "update-ref", "-d", case.branch)
    assert case.review().status == "merged"
    assert case.tip("HEAD") == merged
    assert case.state.get_task(case.task.id).status == "done"


@pytest.mark.parametrize("change", ["attempt", "token", "sha", "summary", "unfenced"])
def test_reject_modified_or_unfenced_report_without_resolving(case, change):
    updates = {
        "attempt": {},
        "token": {"fencing_token": case.lease.fencing_token + 1},
        "sha": {"commit_sha": case.base},
        "summary": {"summary": "altered"},
        "unfenced": {"fencing_token": None},
    }
    with pytest.raises(AttemptLeaseLostError):
        case.review(
            case.report.model_copy(update=updates[change]),
            2 if change == "attempt" else 1,
        )
    assert case.tip("HEAD") == case.base
    assert not case.resolved
    assert not git(case.repo, "for-each-ref", "refs/codefury/attempts/")
    assert case.state.get_task(case.task.id).status == "review"


@pytest.mark.parametrize("completed", [False, True])
def test_newer_fence_blocks_old_review_even_with_identical_commit(case, completed):
    with PostgresStateStore(case.state.dsn) as other:
        latest = other.claim_attempt(case.task.id, 2, "other")
        assert latest.fencing_token > case.lease.fencing_token
        if completed:
            report = case.report.model_copy(
                update={"fencing_token": latest.fencing_token}
            )
            assert other.complete_attempt(latest, report, "review")
    with pytest.raises(AttemptLeaseLostError):
        case.review()
    assert not case.resolved
    assert case.tip("HEAD") == case.base
    assert case.state.get_task(case.task.id).status == (
        "review" if completed else "in_progress"
    )
    if completed:
        assert case.review(report, attempt=2).status == "merged"


def test_immutable_attempt_cannot_be_repointed(case):
    git(case.repo, "update-ref", case.frozen, case.base)
    outcome = case.review()
    assert outcome.status == "failed" and "immutable" in outcome.blockers[0]
    assert case.tip(case.frozen) == case.tip("HEAD") == case.base


@pytest.mark.parametrize("race", ["target", "worker", "frozen", "main"])
def test_changed_expected_tip_aborts_entire_git_transaction(case, race, monkeypatch):
    target = service.integration_ref(case.tasks[1])
    git(case.repo, "update-ref", target, case.base)
    winner = git(
        case.repo, "commit-tree", "HEAD^{tree}", "-p", case.base, "-m", "winner"
    )
    original = service._Publication._candidate

    def change_after_snapshot(self, base, sha):
        merged = original(self, base, sha)
        ref = {
            "target": target,
            "worker": case.branch,
            "frozen": case.frozen,
            "main": "refs/heads/main",
        }[race]
        git(case.repo, "update-ref", ref, winner)
        return merged

    monkeypatch.setattr(service._Publication, "_candidate", change_after_snapshot)
    assert case.review().status == "failed"
    assert case.tip("HEAD") == (winner if race == "main" else case.base)
    assert case.tip(target) == (winner if race == "target" else case.base)
    assert not git(case.repo, "for-each-ref", "refs/heads/codefury/project")
    assert not git(case.repo, "for-each-ref", "refs/heads/codefury/manager/")


def test_domain_reconciliation_uses_persisted_hierarchy(case):
    lead = case.tasks[1]
    recon = case.task.model_copy(update={"parent_id": lead.id, "status": "review"})
    case.state.save_task(recon)
    result = lead_review(
        lead=lead,
        manager_results=[],
        reports=[case.report],
        reconcile_tasks=[recon],
        reconcile_attempts={},
        max_reconcile_attempts=1,
        worktrees=case.worktrees,
        store=case.state,
        integration=case.gate,
    )
    assert result.merged_recons == [recon.id]
    assert case.tip(service.integration_ref(lead)) == case.tip("HEAD")
    assert case.tip(case.frozen) == case.sha
    assert not git(case.repo, "for-each-ref", "refs/heads/codefury/manager/")


def test_claim_cannot_interleave_between_fence_check_and_ref_transaction(
    case, monkeypatch
):
    psycopg = pytest.importorskip("psycopg")
    transaction = service._Publication._transaction
    attempts = []

    def try_claim(self, commands):
        with PostgresStateStore(case.state.dsn) as other:
            other.connection().execute("SET lock_timeout = '100ms'")
            with pytest.raises(psycopg.errors.LockNotAvailable):
                other.claim_attempt(case.task.id, 2, "contender")
        attempts.append(commands)
        transaction(self, commands)

    monkeypatch.setattr(service._Publication, "_transaction", try_claim)
    assert case.review().status == "merged"
    assert len(attempts) == 2  # attempt pin and integration CAS
    assert case.tip("HEAD^2") == case.sha


def test_noop_attempt_pins_the_base_without_a_synthetic_merge(case):
    git(case.repo, "update-ref", case.branch, case.base)
    lease = case.state.claim_attempt(case.task.id, 2, "another")
    report = case.report.model_copy(
        update={"commit_sha": case.base, "fencing_token": lease.fencing_token}
    )
    assert case.state.complete_attempt(lease, report, "review")
    assert case.review(report, 2).status == "merged"
    frozen = service.attempt_ref(case.task.id, 2, lease.fencing_token)
    assert case.tip(frozen) == case.tip("HEAD") == case.base
    assert case.tip("refs/heads/codefury/project") == case.base


def test_lost_git_acknowledgement_remains_replayable(case, monkeypatch):
    transaction = service._Publication._transaction

    def lose_ack(self, commands):
        transaction(self, commands)
        if any("refs/codefury/published/" in item for item in commands):
            raise RuntimeError("Git acknowledgement lost")

    monkeypatch.setattr(service._Publication, "_transaction", lose_ack)
    with pytest.raises(AttemptLeaseLostError):
        case.review()
    assert not case.resolved
    published = case.tip("HEAD")
    assert published != case.base
    assert case.review().status == "merged"
    assert case.tip("HEAD") == published


def test_done_replay_after_target_rollback_does_not_claim_success(case):
    assert case.review().status == "merged"
    git(case.repo, "update-ref", "refs/heads/main", case.base)
    with pytest.raises(AttemptLeaseLostError):
        case.review()
    assert case.tip("HEAD") == case.base


def test_recover_failed_decision_without_republishing(case):
    # Simulate a crash after the status commit but before DAG completion.
    case.state.set_task_status(case.task.id, "failed")
    case.state.close()
    with pytest.raises(AttemptLeaseLostError):
        case.review(case.report.model_copy(update={"summary": "changed"}))
    outcome = case.review()
    assert outcome.status == "failed" and "previous publication failed" in outcome.blockers[0]
    assert case.tip("HEAD") == case.base
    assert case.resolved == [(case.task.id, 1, False)]
