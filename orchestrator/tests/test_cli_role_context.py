"""An isolated CLI hierarchy: committed evidence in, scoped report receipt out."""

import json
import os
import subprocess
from uuid import uuid4

import pytest
import yaml
from click.testing import CliRunner
from orchestrator.contracts import Task
from orchestrator.execution.runner import worker_environment
from orchestrator.graph.decompose import (
    SingleWorkerDecomposer,
    StaticDomainDecomposer,
    StaticEpicDecomposer,
)
from orchestrator.main import cli
from orchestrator.memory.role_context import load_context

DSN = os.getenv("TEST_POSTGRES_DSN")


def test_child_environment_unchanged_by_default(monkeypatch):
    monkeypatch.delenv("CODEFURY_CONTEXT_POLICY", raising=False)
    monkeypatch.delenv("CODEFURY_WORKER_TOKEN", raising=False)
    monkeypatch.delenv("CODEFURY_WORKER_READ_TOKEN", raising=False)
    assert worker_environment() is None
    custom = {"DATABASE_URL": "user", "OTHER": "yes"}
    assert worker_environment(custom) is custom
    monkeypatch.setenv("CODEFURY_CONTEXT_POLICY", "grants.json")
    assert worker_environment(custom) == {"OTHER": "yes"}


def test_child_environment_scrubs_service_tokens(monkeypatch):
    # ANC-24: a configured worker-service token triggers scrubbing even
    # without the context-policy feature, so task subprocesses never
    # inherit coordinator credentials.
    monkeypatch.delenv("CODEFURY_CONTEXT_POLICY", raising=False)
    monkeypatch.setenv("CODEFURY_WORKER_TOKEN", "service-secret")
    inherited = worker_environment()
    assert inherited is not None
    assert "CODEFURY_WORKER_TOKEN" not in inherited

    custom = {"CODEFURY_WORKER_READ_TOKEN": "read-secret", "OTHER": "yes"}
    assert worker_environment(custom) == {"OTHER": "yes"}

    # A configured per-endpoint token env name (custom token_env in YAML)
    # is scrubbed too when the runner plumbing passes it through.
    monkeypatch.delenv("CODEFURY_WORKER_TOKEN", raising=False)
    custom_named = {"CUSTOM_NODE_TOKEN": "node-secret", "OTHER": "yes"}
    assert worker_environment(
        custom_named, scrub_env_names={"CUSTOM_NODE_TOKEN"}
    ) == {"OTHER": "yes"}


@pytest.mark.skipif(not DSN, reason="set TEST_POSTGRES_DSN")
def test_cli_hierarchy(monkeypatch, tmp_path, git_init, python_bin):
    repo = tmp_path / "checkout"
    git_init(repo)
    monkeypatch.chdir(repo)
    runtime = tmp_path / "runtime"
    (runtime / "backend").mkdir(parents=True)
    for location in ("backend/repo_map.md", "PROJECT_STATE.md"):
        (runtime / location).write_text("DIRTY LOCAL HISTORY")
        path = repo / "domains" / location
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("## Billing\nquote: committed map")
    (repo / "api.py").write_text("def quote(): return 'trusted source'\n")
    (repo / "app.py").write_text("def checkout(): return quote()\n")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    git("add", ".")
    git("commit", "-m", "baseline")
    sha = git("rev-parse", "HEAD")
    tenant = uuid4().hex
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "tenant": tenant,
                "repo": str(repo.resolve()),
                "roles": {
                    role: {
                        "paths": ["api.py", "app.py", "domains"],
                        "reports": True,
                        "max_tokens": 1400,
                    }
                    for role in ("architect", "lead", "manager", "worker")
                },
            }
        )
    )
    check = (
        "import os; assert not {'CODEFURY_CONTEXT_POLICY','CODEFURY_DATABASE_URL',"
        "'DATABASE_URL','TEST_POSTGRES_DSN'}.intersection(os.environ)"
    )
    script = (
        check
        + "; import sys,pathlib; pathlib.Path('captured.txt').write_text(sys.argv[-1])"
    )
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "storage": {"backend": "postgres"},
                "paths": {"domains": str(runtime)},
                "execution": {
                    "worker_command": [python_bin, "-c", script],
                    "test_command": [python_bin, "-c", check],
                },
            }
        )
    )
    monkeypatch.setenv("CODEFURY_CONTEXT_POLICY", str(policy))
    monkeypatch.setenv("CODEFURY_DATABASE_URL", DSN)
    for name in ("WORKER_CMD", "ZCODE_CMD"):
        monkeypatch.delenv(name, raising=False)

    def run(*args):
        result = CliRunner().invoke(
            cli, [*args, "--config", str(config)], catch_exceptions=False
        )
        assert result.exit_code == 0, result.output

    captured = {}

    def watch(planner, role):
        original = planner.decompose

        def decompose(self, task, context=""):
            captured[role] = context
            return original(self, task, context=context)

        monkeypatch.setattr(planner, "decompose", decompose)

    watch(StaticEpicDecomposer, "architect")
    watch(StaticDomainDecomposer, "lead")
    watch(SingleWorkerDecomposer, "manager")
    run("repo-index", "--tenant", tenant, "--revision", sha)
    run("start", "--epic", "quote", "--domain-goal", "quote:backend")
    run("lead", "--goal", "quote", "--manager-goal", "quote", "--domain", "backend")
    prompt = (repo / "captured.txt").read_text()
    captured["worker"] = prompt.split("You are a Worker")[0]
    assert set(captured) == {"architect", "lead", "manager", "worker"}
    for role, block in captured.items():
        assert f"{role} evidence at {sha}" in block
        assert len(block.encode()) <= 1400
        assert "DIRTY LOCAL HISTORY" not in block
    assert "trusted source" in prompt and "committed map" in captured["lead"]
    assert "trusted source" not in captured["architect"]
    assert json.loads(captured["manager"].splitlines()[1])["kind"] == "reference"
    head = git("rev-parse", "HEAD")
    assert head != sha
    run("repo-index", "--tenant", tenant, "--revision", head)
    manager = Task(
        id=uuid4().hex,
        parent_id=None,
        level=1,
        domain="backend",
        goal="quote",
        deliverable="quote",
        status="pending",
    )
    report = load_context(DSN, ()).render("manager", manager, str(repo.resolve()), head)
    receipt = json.loads(report.splitlines()[1])
    assert receipt["kind"] == "report"
    assert receipt["worker_commit"] == git("rev-parse", "HEAD^2")
    assert head in report
