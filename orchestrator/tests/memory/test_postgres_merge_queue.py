"""Concurrent Manager reviews, independent SQL sessions and a real Git target."""

import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import pytest
from merge_queue_support import DSN, Project, git

from orchestrator.contracts import Task
from orchestrator.execution.attempt_heartbeat import AttemptLeaseLostError
from orchestrator.graph.domain_lead import lead_review
from orchestrator.memory.postgres_merge_queue import PostgresMergeQueue
from orchestrator.memory.postgres_store import PostgresStateStore

pytestmark = pytest.mark.skipif(not DSN, reason="TEST_POSTGRES_DSN not configured")


@pytest.fixture
def project(tmp_path, git_init, python_bin):
    pytest.importorskip("psycopg")
    with PostgresStateStore(DSN) as store:
        store.init_schema()
        yield Project(tmp_path, git_init, python_bin, store)


def wait_for(condition):
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting for gate or queue"
        time.sleep(0.02)


def test_contending_reviews_rebuild_on_latest_tip_while_other_target_progresses(
    project,
    tmp_path,
    git_init,
    python_bin,
):
    alpha, beta = project.submit("alpha", "one"), project.submit("beta", "two")
    log, release = tmp_path / "checks", tmp_path / "release"
    project.gate.test_command[2:] = [
        """from pathlib import Path
import sys, time, subprocess
log, release = map(Path,sys.argv[1:])
files = sorted(p.name for p in Path.cwd().iterdir() if p.is_file())
with log.open('a') as f:
    print(*files, subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),file=f)
assert 'alpha' in files
if 'beta' not in files:
    while not release.exists(): time.sleep(.02)
""",
        str(log),
        str(release),
    ]
    other = Project(tmp_path / "other", git_init, python_bin, project.store)
    with ThreadPoolExecutor(max_workers=3) as pool:
        one = pool.submit(project.review, alpha)
        try:
            wait_for(log.exists)
            two = pool.submit(project.review, beta)
            wait_for(lambda: project.status(beta) == "queued")
            three = pool.submit(other.review, other.submit("gamma", "three"))
            assert three.result(timeout=10).status == "merged"
            assert not two.done()
            assert project.tip() == project.base
        finally:
            release.touch()
        assert one.result().status == two.result().status == "merged"
    assert log.read_text().splitlines() == [
        f"alpha {project.tip('HEAD^1')}",
        f"alpha beta {project.tip()}",
    ]
    assert project.tip("HEAD^1^2") == alpha.commit_sha
    assert project.tip("HEAD^2") == beta.commit_sha
    assert project.tip("codefury/project") == project.tip()
    assert (project.repo / "alpha").read_text() == "one"
    assert (project.repo / "beta").read_text() == "two"


def test_failing_combination_never_publishes_and_replays_rejection(project, tmp_path):
    a, b = project.submit("a", "ok"), project.submit("b", "bad together")
    log = tmp_path / "runs"
    project.gate.test_command[2:] = [
        """from pathlib import Path
import sys
with Path(sys.argv[1]).open("a") as log: print("ran", file=log)
assert not (Path("a").exists() and Path("b").exists())
""",
        str(log),
    ]
    assert project.review(a).status == "merged"
    before = project.tip()
    result = project.review(b)
    assert (
        result.status == "failed" and "integration tests failed" in result.blockers[0]
    )
    assert project.status(b) == "rejected"
    assert project.review(b) == result
    assert log.read_text().splitlines() == ["ran", "ran"]
    assert project.tip() == before == project.tip("codefury/project")
    assert not (project.repo / "b").exists()


def test_conflict_replays_files_and_routes_to_domain_reconciliation(project):
    assert project.review(project.submit("path", "one")).status == "merged"
    current = project.tip()
    b = project.submit("path", "two")
    result = project.review(b)
    assert project.tip() == current and project.status(b) == "conflict"
    assert project.review(b) == result
    lead = Task(
        id=uuid4().hex,
        parent_id=None,
        level=2,
        goal="domain",
        deliverable="both",
        status="pending",
    )
    project.store.save_task(lead)
    kwargs = {
        "lead": lead,
        "worktrees": project.worktrees,
        "store": project.store,
        "integration": project.gate,
        "max_reconcile_attempts": 1,
        "reconcile_attempts": {},
    }
    manager = {
        "task_id": uuid4().hex,
        "final_status": "failed",
        "blockers": result.blockers,
    }
    decision = lead_review(
        **kwargs, manager_results=[manager], reports=[], reconcile_tasks=[]
    )
    recon = Task.model_validate(decision.reconcile[0])
    assert "conflicted files: path" in recon.goal
    combined = project.submit("path", "one + two", task=recon, base=current)
    final = lead_review(
        **kwargs, manager_results=[], reports=[combined], reconcile_tasks=[recon]
    )
    assert final.merged_recons == [recon.id]
    assert project.status(combined) == "merged"
    assert (project.repo / "path").read_text() == "one + two"


@pytest.mark.parametrize("superseded", [False, True])
def test_next_reviewer_drains_abandoned_ticket_or_skips_lost_fence(
    project, monkeypatch, superseded
):
    first, second = project.submit("first", "one"), project.submit("next", "two")

    def crash(*_):
        raise SystemExit()

    with monkeypatch.context() as m:
        m.setattr(PostgresMergeQueue, "_drain_one", crash)
        with pytest.raises(SystemExit):
            project.review(first)
    assert project.status(first) == "queued"
    if superseded:
        assert project.store.claim_attempt(first.task_id, 2, "new-owner")
    assert project.review(second).status == "merged"
    assert project.status(first) == ("stale" if superseded else "merged")
    assert (project.repo / "first").exists() is not superseded
    if superseded:
        assert project.store.get_task(first.task_id).status == "in_progress"
        with pytest.raises(AttemptLeaseLostError):
            project.review(first)


@pytest.mark.parametrize("point", ["before_checkout", "after_checkout"])
def test_process_dies_after_git_commit_before_sql_commit(project, tmp_path, point):
    task = project.submit("accepted", "keep me")
    log = tmp_path / "runs"
    project.gate.test_command[2:] = [
        "import sys; open(sys.argv[1],'a').write('ran')",
        str(log),
    ]
    code = """import os,sys
from pathlib import Path
from orchestrator.execution.repository_service import RepositoryService, _Publication
from orchestrator.execution.integration_gate import IntegrationGate
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.memory.postgres_store import PostgresStateStore
repo = Path(sys.argv[1])
task = sys.argv[2]
with PostgresStateStore(os.environ["TEST_POSTGRES_DSN"]) as state:
    if sys.argv[3] == "before_checkout":
        command = _Publication._git
        def interrupt(self, *args, **kwargs):
            if args[:2] == ("read-tree", "-u"):
                os._exit(91)
            return command(self, *args, **kwargs)
        _Publication._git = interrupt
    else:
        PostgresStateStore.set_task_status = lambda *_: os._exit(91)
    RepositoryService(WorktreeManager(repo,repo.parent/"workers"),state).publish(
        task,state.authoritative_report(task),1,integration=IntegrationGate(repo,sys.argv[4:],20))
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(project.repo),
            task.task_id,
            point,
            *project.gate.test_command,
        ],
        cwd=Path(__file__).resolve().parents[2],
        timeout=30,
        check=False,
    )
    assert result.returncode == 91
    assert project.status(task) == "queued"
    assert project.store.get_task(task.task_id).status == "review"
    merged = project.tip()
    assert project.tip("HEAD^2") == task.commit_sha
    git(
        project.repo,
        "update-ref",
        "-d",
        "refs/heads/" + project.worktrees.branch_name(task.task_id),
    )
    path = project.repo / "accepted"
    if point == "before_checkout":
        assert not path.exists()
        path.write_text("local edit")
        with pytest.raises(AttemptLeaseLostError):
            project.review(task)
        assert path.read_text() == "local edit"
        path.rename(project.repo / "saved")
    assert project.review(task).status == project.review(task).status == "merged"
    assert path.read_text() == "keep me"
    assert project.status(task) == "merged" and project.tip() == merged
    assert log.read_text() == "ran"


def test_lost_database_session_after_testing_aborts_before_cas(project, monkeypatch):
    psycopg = pytest.importorskip("psycopg")
    proposal = project.submit("first", "one")
    ping = PostgresMergeQueue.check_connection

    def lose_connection(self):
        self._store.connection().close()
        ping(self)

    with monkeypatch.context() as patch:
        patch.setattr(PostgresMergeQueue, "check_connection", lose_connection)
        with pytest.raises(psycopg.OperationalError):
            project.review(proposal)
    assert project.status(proposal) == "queued"
    assert project.tip() == project.base
    assert project.review(proposal).status == "merged"


def test_replay_cannot_silently_weaken_an_unfinished_gate(project, monkeypatch):
    proposal = project.submit("first", "one")

    def interrupt(*_):
        raise SystemExit()

    with monkeypatch.context() as patch:
        patch.setattr(PostgresMergeQueue, "_drain_one", interrupt)
        with pytest.raises(SystemExit):
            project.review(proposal)
    project.gate.test_command[-1] = "print('different gate')"
    with pytest.raises(AttemptLeaseLostError, match="original test configuration"):
        project.review(proposal)
    assert project.status(proposal) == "queued"
    assert project.tip() == project.base
    project.gate.test_command[-1] = "pass"
    assert project.review(proposal).status == "merged"


def test_duplicate_reviewers_run_one_gate_and_create_one_merge(project, tmp_path):
    proposal = project.submit("single", "once")
    log = tmp_path / "runs"
    project.gate.test_command[2:] = [
        "import sys; open(sys.argv[1],'a').write('ran')",
        str(log),
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(project.review, [proposal, proposal]))
    assert results[0] == results[1] and results[0].status == "merged"
    assert log.read_text() == "ran"
    assert project.tip("HEAD^1") == project.base
    assert project.tip("HEAD^2") == proposal.commit_sha
