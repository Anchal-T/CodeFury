"""Real PostgreSQL, immutable commits, scoped role grants and accepted reports."""

import json
import os
import subprocess
from uuid import uuid4

import pytest

from orchestrator.contracts import Report, Task
from orchestrator.memory.context_policy import LEVELS, Grant, Policy
from orchestrator.memory.postgres_store import PostgresStateStore
from orchestrator.memory.repository_index import RepositoryIndex
from orchestrator.memory.role_context import RoleContext

DSN = os.getenv("TEST_POSTGRES_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="set TEST_POSTGRES_DSN")


def commit(repo):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    git("add", ".")
    git("commit", "-m", "fixture")
    return git("rev-parse", "HEAD")


def job(level=0, domain="backend", deps=()):
    return Task(
        id=uuid4().hex,
        parent_id=None,
        status="pending",
        goal="quote",
        deliverable="quote",
        level=level,
        domain=domain,
        dependencies=list(deps),
    )


def records(block):
    return [json.loads(line) for line in block.strip().splitlines()[1:]]


@pytest.fixture()
def scoped(tmp_path, git_init):
    git_init(tmp_path)
    grant = Grant(
        paths=("app", "domains", "PROJECT_STATE.md"), reports=True, max_tokens=2400
    )
    policy = Policy(
        tenant=uuid4().hex, repo=str(tmp_path), roles=dict.fromkeys(LEVELS, grant)
    )
    files = {
        "app/billing.py": "def quote(): return 'approved'",
        "app/client.py": "def caller(): return quote()",
        "domains/backend/repo_map.md": "## Billing\nquote domain",
        "domains/frontend/repo_map.md": "## Interface\nquote frontend only",
        "PROJECT_STATE.md": "## Plan\nquote project overview",
        **{f"aaa/{i}.py": "def quote(): return 'not authorized'" for i in range(8)},
    }
    for name, text in files.items():
        target = tmp_path / name
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_text(text)
    revision = commit(tmp_path)
    with PostgresStateStore(DSN) as store:
        store.init_schema()
        index = RepositoryIndex(DSN, tenant=policy.tenant, repo=tmp_path)
        index.build(revision)
        yield policy, index, revision, store


def test_role_priorities_and_prefilter_permissions(scoped):
    policy, _, rev, _ = scoped
    ctx = RoleContext(DSN, policy)
    outputs = {
        role: ctx.render(role, job(level), policy.repo, rev, attempt=1)
        for role, level in LEVELS.items()
    }
    for role, block in outputs.items():
        assert rev in block and len(block.encode()) <= 2400
        assert "not authorized" not in block
        for row in records(block):
            assert len(row["blob"]) == 40 and row["line"] > 0
        if role != "architect":
            assert "frontend only" not in block
            assert "project overview" not in block
    assert records(outputs["worker"])[0]["symbol"] == "quote"
    assert records(outputs["manager"])[0]["kind"] == "reference"
    assert records(outputs["lead"])[0]["kind"] == "map"
    assert "project overview" in outputs["architect"]
    assert {h["kind"] for h in records(outputs["architect"])} == {"map"}


def test_deny_unknown_role_wrong_level_repo_tenant_and_missing_snapshot(scoped):
    policy, _, rev, _ = scoped
    ctx = RoleContext(DSN, policy)
    assert ctx.render("lead", job(0), policy.repo, rev) == ""
    assert ctx.render("lead", job(2), policy.repo + "x", rev) == ""
    assert ctx.render("manager", job(1), policy.repo, "HEAD") == ""
    assert ctx.render("lead", job(2), policy.repo, "1" * 40) == ""
    for change in ({"roles": {}}, {"tenant": "other"}):
        other = RoleContext(DSN, policy.model_copy(update=change))
        assert other.render("lead", job(2), policy.repo, rev) == ""

    def unavailable():
        raise RuntimeError("no branch")

    assert ctx.plan("lead", job(2), policy.repo, unavailable) == ""


def test_pin_empty_then_retry_and_revoke_scope(scoped, tmp_path):
    policy, index, old, _ = scoped
    ctx = RoleContext(DSN, policy)
    task = job()
    (tmp_path / "app/billing.py").write_text("def quote(): return 'current'")
    new = commit(tmp_path)
    assert ctx.render("worker", task, policy.repo, new, attempt=1) == ""
    index.build(new)
    reopened = RoleContext(DSN, policy)
    assert reopened.render("worker", task, policy.repo, new, attempt=1) == ""
    block = reopened.render("worker", task, policy.repo, new, attempt=2)
    assert "current" in block and "approved" not in block and old not in block
    other = RoleContext(DSN, policy.model_copy(update={"roles": {"worker": Grant()}}))
    assert other.render("worker", task, policy.repo, new, attempt=2) == ""


def test_only_scoped_accepted_reports_and_no_worker_output(scoped, tmp_path):
    policy, index, rev, store = scoped
    ctx = RoleContext(DSN, policy)
    child = job()
    store.save_task(child)
    lease = store.claim_attempt(child.id, 1, "owner")
    report = Report(
        task_id=child.id,
        agent="worker",
        summary="private output",
        tests_passed=True,
        tokens_used=27,
        commit_sha=rev,
        fencing_token=lease.fencing_token,
    )
    assert store.complete_attempt(lease, report, "review")
    ctx.observe(child, policy.repo, report)
    dependent = job(deps=[child.id])

    def lookup(task):
        return ctx.render("worker", task, policy.repo, rev, attempt=1)

    assert "report" not in lookup(job(deps=[child.id]))
    store.set_task_status(child.id, "done")
    assert child.id not in lookup(job(deps=[child.id]))
    subprocess.run(
        ["git", "update-ref", "refs/heads/codefury/project", rev],
        cwd=tmp_path,
        check=True,
    )
    ctx.published(tmp_path, report)
    block = lookup(dependent)
    row = next(h for h in records(block) if h["kind"] == "report")
    assert (row["task"], row["tokens"], row["fence"]) == (
        child.id,
        27,
        lease.fencing_token,
    )
    assert "private output" not in block
    assert child.id not in lookup(job())
    assert child.id not in lookup(job(domain="frontend", deps=[child.id]))
    restricted = policy.model_copy(update={"roles": {"manager": Grant(paths=("app",))}})
    assert child.id not in RoleContext(DSN, restricted).render(
        "manager", job(1), policy.repo, rev
    )
    assert (
        records(ctx.render("manager", job(1), policy.repo, rev))[0]["kind"] == "report"
    )
    foreign = policy.model_copy(update={"tenant": "neighbor"})
    RepositoryIndex(DSN, tenant=foreign.tenant, repo=tmp_path).build(rev)
    assert child.id not in RoleContext(DSN, foreign).render(
        "manager", job(1), policy.repo, rev
    )
    (tmp_path / "app/new.py").write_text("def x(): pass")
    newer = commit(tmp_path)
    index.build(newer)
    assert child.id not in ctx.render("manager", job(1), policy.repo, newer)


def test_scoped_failure_is_empty_not_an_unpinned_fallback(scoped, monkeypatch):
    policy, _, rev, store = scoped
    ctx = RoleContext(DSN, policy)
    store.role_context = ctx
    from orchestrator.memory.vector import auto_memory

    monkeypatch.delenv("ORCHESTRATOR_SEMANTIC", raising=False)
    assert auto_memory(store) is None

    def failure(*args, **kwargs):
        raise RuntimeError("optional provider is down")

    monkeypatch.setattr(RepositoryIndex, "search", failure)
    assert ctx.render("worker", job(), policy.repo, rev, attempt=1) == ""


def test_semantic_query_keeps_only_authorized_top_symbol(scoped, monkeypatch, tmp_path):
    import numpy as np

    policy, _, rev, _ = scoped

    class Encoder:
        DEFAULT_MODEL_NAME = "fixture"

        def embed(self, texts):
            return [
                np.array([1, 0])
                if "estimate" in t or "approved" in t or "not authorized" in t
                else np.array([0, 1])
                for t in texts
            ]

    monkeypatch.setattr("orchestrator.memory.role_context.FastEmbedder", Encoder)
    RepositoryIndex(
        DSN, tenant=policy.tenant, repo=tmp_path, model=Encoder(), model_id="fixture"
    ).build(rev)
    policy = policy.model_copy(update={"semantic": True})
    task = job().model_copy(update={"goal": "estimate"})
    block = RoleContext(DSN, policy).render("worker", task, policy.repo, rev, attempt=1)
    assert records(block)[0]["symbol"] == "quote"
    assert "not authorized" not in block
