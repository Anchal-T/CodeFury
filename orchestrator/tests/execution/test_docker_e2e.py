"""Full Manager→Worker Service→Docker runtime acceptance test."""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from local_executor_support import _git
from orchestrator.config_models import DockerRuntimeConfig
from orchestrator.contracts import Task
from orchestrator.execution.cli_runner import AgentCliRunner
from orchestrator.execution.docker_runtime import DockerRuntime
from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.remote_executor import RemoteExecutor
from orchestrator.execution.worker_service import create_app
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.governance.retry_policy import RetryPolicy
from orchestrator.graph.build_graph import build_graph
from orchestrator.graph.decompose import StaticDecomposer
from orchestrator.memory.store import StateStore

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOCKERFILE = PROJECT_ROOT / "docker" / "worker.Dockerfile"


def _docker_worker_containers() -> set[str]:
    proc = subprocess.run(
        [
            "docker",
            "ps",
            "--all",
            "--quiet",
            "--filter",
            "label=io.codefury.runtime=docker",
        ],
        capture_output=True,
        text=True,
        shell=False,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    return set(proc.stdout.splitlines())


@pytest.mark.slow
@pytest.mark.docker
@pytest.mark.parametrize("object_format", ["sha1", "sha256"])
def test_manager_merges_three_independent_docker_workers(
    tmp_path: Path, git_init, python_bin: str, object_format: str
) -> None:
    daemon = subprocess.run(
        ["docker", "info", "--format", "{{.ServerVersion}}"],
        capture_output=True,
        text=True,
        shell=False,
        timeout=10,
    )
    if daemon.returncode != 0:
        pytest.skip(f"Docker daemon unavailable: {daemon.stderr.strip()}")

    image = "codefury-worker:container-test"
    build = subprocess.run(
        [
            "docker",
            "build",
            "--tag",
            image,
            "--file",
            str(DOCKERFILE),
            str(PROJECT_ROOT),
        ],
        capture_output=True,
        text=True,
        shell=False,
        timeout=300,
    )
    assert build.returncode == 0, (
        f"Docker image build failed:\n{build.stdout}\n{build.stderr}"
    )

    integration_repo = tmp_path / "integration-repo"
    integration_repo.mkdir()
    if object_format == "sha1":
        git_init(integration_repo)
    else:
        init = subprocess.run(
            ["git", "init", "--object-format=sha256"],
            cwd=integration_repo,
            capture_output=True,
            text=True,
            shell=False,
            check=False,
        )
        assert init.returncode == 0, init.stderr
        _git(["symbolic-ref", "HEAD", "refs/heads/main"], cwd=integration_repo)
        _git(["config", "user.email", "test@example.com"], cwd=integration_repo)
        _git(["config", "user.name", "Test"], cwd=integration_repo)
    tests = integration_repo / "tests"
    tests.mkdir()
    (integration_repo / ".gitignore").write_text(
        "__pycache__/\n.pytest_cache/\n*.py[cod]\n", encoding="utf-8"
    )
    (tests / "test_generated_module.py").write_text(
        "from pathlib import Path\n\n"
        "def test_fake_worker_generates_module():\n"
        "    assert list(Path('.').glob('module_*.py'))\n",
        encoding="utf-8",
    )
    (tests / "test_unrequested.py").write_text(
        "def test_unrequested_suite_is_not_run():\n"
        "    raise AssertionError('this test was not requested')\n",
        encoding="utf-8",
    )
    _git(["add", "-A"], cwd=integration_repo)
    _git(["commit", "-m", "initial test"], cwd=integration_repo)
    base_sha = _git(["rev-parse", "HEAD"], cwd=integration_repo)
    assert len(base_sha) == (40 if object_format == "sha1" else 64)

    worker_repo = tmp_path / "worker-repo"
    clone = subprocess.run(
        ["git", "clone", "--no-hardlinks", str(integration_repo), str(worker_repo)],
        capture_output=True,
        text=True,
        shell=False,
    )
    assert clone.returncode == 0, clone.stderr
    _git(["config", "user.name", "Worker Service"], cwd=worker_repo)
    _git(["config", "user.email", "worker-service@example.test"], cwd=worker_repo)

    service_worktrees = WorktreeManager(worker_repo, tmp_path / "service-workspaces")
    runner = AgentCliRunner(
        command=["python", "/opt/codefury/fake_worker.py"], timeout=30.0
    )
    runtime = DockerRuntime(
        docker_config=DockerRuntimeConfig(
            image=image,
            cpu_limit=1.0,
            memory_limit_mb=512,
            network="none",
        )
    )
    service_executor = LocalExecutor(
        worktrees=service_worktrees,
        runner=runner,
        runtime=runtime,
        repo_id=str(integration_repo.resolve()),
        worker_timeout_s=30.0,
        max_workers=3,
    )
    service_client = TestClient(create_app(service_executor, service_worktrees))
    integration_worktrees = WorktreeManager(
        integration_repo, tmp_path / "orchestrator-workspaces"
    )
    remote = RemoteExecutor(
        base_url="http://127.0.0.1:8765",
        worktrees=integration_worktrees,
        repo_id=str(integration_repo.resolve()),
        worker_timeout_s=30.0,
        poll_interval_s=0.01,
        client=service_client,
    )
    store = StateStore(tmp_path / "orchestrator.db")
    store.init_schema()
    parent = Task(
        id="manager-docker",
        parent_id=None,
        level=1,
        goal="generate three independent modules in isolated workers",
        deliverable="three generated modules are reviewed and merged",
        dependencies=[],
        status="pending",
        assigned_to=None,
    )
    store.save_task(parent)
    containers_before = _docker_worker_containers()

    try:
        graph = build_graph(
            store=store,
            worktrees=integration_worktrees,
            executor=remote,
            repo_id=remote.repo_id,
            base_sha_provider=integration_worktrees.head_sha,
            worker_timeout_s=30.0,
            decomposer=StaticDecomposer(
                [
                    "generate module alpha",
                    "generate module beta",
                    "generate module gamma",
                ]
            ),
            retry_policy=RetryPolicy(max_worker_retries=0, max_manager_escalations=0),
            test_command=[
                python_bin,
                "-m",
                "pytest",
                "-q",
                "tests/test_generated_module.py",
            ],
            max_workers=3,
            review_resolver=remote.resolve_review,
        )
        result = asyncio.run(
            asyncio.wait_for(
                graph.ainvoke({"manager_task": parent.model_dump()}), timeout=180
            )
        )

        assert result["final_status"] == "review", {
            "reports": [
                (
                    report["task_id"],
                    report["summary"],
                    report["blockers"],
                    report["tests_passed"],
                )
                for report in result.get("reports", [])
            ],
            "blockers": result.get("blockers"),
            "merged": result.get("merged"),
        }
        assert len(result["merged"]) == 3
        modules = list(integration_repo.glob("module_*.py"))
        assert len(modules) == 3
        for task_id in result["merged"]:
            report = store.latest_report(task_id)
            assert report is not None and report.tests_passed
            assert report.tokens_used > 0
        assert _docker_worker_containers() <= containers_before
    finally:
        remote.shutdown()
        service_client.close()
        service_executor.shutdown()
        store.close()
