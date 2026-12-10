"""Slow proof of Manager fan-out over three local Worker Service processes."""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import time
from pathlib import Path
from typing import cast

import httpx
import pytest
from orchestrator.config import Config, ExecutionConfig, PathsConfig, WorkerNodeConfig
from orchestrator.contracts import Task
from orchestrator.execution.build_executor import build_executor
from orchestrator.execution.distributed_executor import DistributedExecutor
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.governance.retry_policy import RetryPolicy
from orchestrator.graph.build_graph import build_graph
from orchestrator.graph.decompose import StaticDecomposer
from orchestrator.memory.store import StateStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FAKE_WORKER = PROJECT_ROOT / "scripts" / "fake_worker.py"
SERVICE_MODULE = "orchestrator.execution.worker_service"


def _git(args: list[str], cwd: Path) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        shell=False,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def _free_port() -> int:
    with socket.socket() as server_socket:
        server_socket.bind(("127.0.0.1", 0))
        return int(server_socket.getsockname()[1])


def _wait_for_service(process: subprocess.Popen[str], url: str) -> None:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if process.poll() is not None:
            output = process.stdout.read() if process.stdout is not None else ""
            pytest.fail(f"Worker Service exited before health check:\n{output}")
        try:
            response = httpx.get(f"{url}/health", timeout=0.25)
            if response.status_code == 200:
                return
        except httpx.RequestError:
            time.sleep(0.05)
    pytest.fail(f"Worker Service at {url} did not become healthy")


def _start_service(
    *,
    python_bin: str,
    repo_root: Path,
    repo_id: str,
    worker_script: Path,
    service_dir: Path,
    port: int,
) -> subprocess.Popen[str]:
    service_dir.mkdir(parents=True, exist_ok=True)
    config_path = service_dir / "config.yaml"
    config_path.write_text(
        "execution:\n"
        "  harness: cli\n"
        f"  worker_command: [{python_bin!r}, {str(worker_script)!r}]\n"
        "  worker_timeout_s: 30\n"
        "concurrency:\n"
        "  max_workers: 1\n"
        "paths:\n"
        f"  workspaces: {str(service_dir / 'workspaces')!r}\n"
        f"  execution_db: {str(service_dir / 'worker-executions.db')!r}\n",
        encoding="utf-8",
    )
    service_env = os.environ.copy()
    for key in (
        "FAKE_WORKER_FAIL",
        "FAKE_WORKER_FAIL_UNTIL_FEEDBACK",
        "FAKE_WORKER_TARGET",
        "FAKE_WORKER_CONTENT",
        "FAKE_WORKER_ROLE",
    ):
        service_env.pop(key, None)
    service_env["FAKE_WORKER_SLEEP_S"] = "0.75"
    process = subprocess.Popen(
        [
            python_bin,
            "-m",
            SERVICE_MODULE,
            "--repo-root",
            str(repo_root),
            "--repo-id",
            repo_id,
            "--config",
            str(config_path),
            "--port",
            str(port),
        ],
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=service_env,
    )
    _wait_for_service(process, f"http://127.0.0.1:{port}")
    return process


def _stop_service(process: subprocess.Popen[str]) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
    if process.stdout is not None:
        process.stdout.close()


@pytest.mark.slow
def test_manager_distributes_six_tasks_across_three_local_services_and_merges(
    tmp_path: Path, git_init, python_bin: str
) -> None:
    integration_repo = tmp_path / "integration-repo"
    integration_repo.mkdir()
    git_init(integration_repo)
    (integration_repo / "tests").mkdir()
    (integration_repo / ".gitignore").write_text(
        "__pycache__/\n*.py[cod]\n", encoding="utf-8"
    )
    (integration_repo / "tests" / "test_worker_outputs.py").write_text(
        "from pathlib import Path\n\n"
        "def test_worker_generated_modules_exist():\n"
        "    assert list(Path('.').glob('module_*.py'))\n",
        encoding="utf-8",
    )
    worker_script = integration_repo / "orchestrator" / "scripts" / "fake_worker.py"
    worker_script.parent.mkdir(parents=True)
    worker_script.write_text(FAKE_WORKER.read_text(encoding="utf-8"), encoding="utf-8")
    _git(["add", "-A"], cwd=integration_repo)
    _git(["commit", "-m", "initial distributed test fixture"], cwd=integration_repo)

    processes: list[subprocess.Popen[str]] = []
    ports: list[int] = []
    try:
        for index in range(3):
            worker_repo = tmp_path / f"worker-repo-{index}"
            clone = subprocess.run(
                [
                    "git",
                    "clone",
                    "--no-hardlinks",
                    str(integration_repo),
                    str(worker_repo),
                ],
                capture_output=True,
                text=True,
                shell=False,
                check=False,
            )
            assert clone.returncode == 0, clone.stderr
            _git(["config", "user.name", f"Worker {index}"], cwd=worker_repo)
            _git(
                ["config", "user.email", f"worker-{index}@example.test"],
                cwd=worker_repo,
            )
            port = _free_port()
            ports.append(port)
            processes.append(
                _start_service(
                    python_bin=python_bin,
                    repo_root=worker_repo,
                    repo_id=str(integration_repo.resolve()),
                    worker_script=worker_repo
                    / "orchestrator"
                    / "scripts"
                    / "fake_worker.py",
                    service_dir=tmp_path / f"service-{index}",
                    port=port,
                )
            )

        nodes = [
            WorkerNodeConfig(f"worker-{index}", f"http://127.0.0.1:{port}")
            for index, port in enumerate(ports)
        ]
        config_base = tmp_path / "coordinator-config"
        config_base.mkdir()
        config = Config(
            paths=PathsConfig(assignment_db=Path("./data/worker-assignments.db")),
            execution=ExecutionConfig(
                executor="distributed",
                nodes=nodes,
                remote_request_timeout_s=3.0,
                remote_poll_interval_s=0.05,
                remote_recovery_deadline_s=10.0,
                remote_max_backoff_s=0.2,
                worker_timeout_s=30.0,
            ),
        )
        worktrees = WorktreeManager(
            integration_repo, tmp_path / "coordinator-workspaces"
        )
        executor = cast(
            DistributedExecutor,
            build_executor(
                config, worktrees, integration_repo, config_base=config_base
            ),
        )
        state_store = StateStore(tmp_path / "manager.db")
        state_store.init_schema()
        parent = Task(
            id="manager-distributed-e2e",
            parent_id=None,
            level=1,
            goal="run six independently routed worker tasks",
            deliverable="all six worker modules are tested and merged",
            dependencies=[],
            status="pending",
            assigned_to=None,
        )
        state_store.save_task(parent)

        try:
            graph = build_graph(
                store=state_store,
                worktrees=worktrees,
                executor=executor,
                repo_id=executor.repo_id,
                base_sha_provider=worktrees.head_sha,
                worker_timeout_s=30.0,
                decomposer=StaticDecomposer(
                    [
                        "create worker module one",
                        "create worker module two",
                        "create worker module three",
                        "create worker module four",
                        "create worker module five",
                        "create worker module six",
                    ]
                ),
                retry_policy=RetryPolicy(
                    max_worker_retries=0, max_manager_escalations=0
                ),
                test_command=[python_bin, "-m", "pytest", "-q"],
                max_workers=3,
                review_resolver=executor.resolve_review,
            )
            result = asyncio.run(
                asyncio.wait_for(
                    graph.ainvoke({"manager_task": parent.model_dump()}), timeout=90
                )
            )
            assert result["final_status"] == "review", (
                f"status={result.get('final_status')}; blockers={result.get('blockers')}; "
                f"attempts={result.get('attempts')}; reports="
                f"{[(task_id, state_store.latest_report(task_id)) for task_id in result.get('attempts', {})]}"
            )
            assert len(result["merged"]) == 6
            assert len(list(integration_repo.glob("module_*.py"))) == 6
            assigned_nodes = set()
            for task_id in result["attempts"]:
                report = state_store.latest_report(task_id)
                assert report is not None and report.tests_passed
                assignment = executor._assignments.get_for_request(
                    executor.repo_id, task_id, 1
                )
                assert assignment is not None
                assert assignment.state == "succeeded"
                assert assignment.result is not None
                assigned_nodes.add(assignment.node_id)
            assert assigned_nodes == {node.node_id for node in nodes}
        finally:
            executor.shutdown()
            state_store.close()
    finally:
        for process in processes:
            _stop_service(process)


@pytest.mark.slow
def test_cross_node_retry_syncs_and_merges_previous_failed_attempt(
    tmp_path: Path, git_init, python_bin: str
) -> None:
    integration_repo = tmp_path / "retry-integration-repo"
    integration_repo.mkdir()
    git_init(integration_repo)
    (integration_repo / "tests").mkdir()
    (integration_repo / ".gitignore").write_text(
        "__pycache__/\n*.py[cod]\n", encoding="utf-8"
    )
    (integration_repo / "tests" / "test_retry_outputs.py").write_text(
        "from pathlib import Path\n\n"
        "def test_retry_keeps_previous_attempt_output():\n"
        "    assert len(list(Path('.').glob('module_*.py'))) >= 2\n",
        encoding="utf-8",
    )
    worker_script = integration_repo / "orchestrator" / "scripts" / "fake_worker.py"
    worker_script.parent.mkdir(parents=True)
    worker_script.write_text(FAKE_WORKER.read_text(encoding="utf-8"), encoding="utf-8")
    _git(["add", "-A"], cwd=integration_repo)
    _git(["commit", "-m", "initial cross-node retry fixture"], cwd=integration_repo)

    processes: dict[str, subprocess.Popen[str]] = {}
    nodes: list[WorkerNodeConfig] = []
    executor: DistributedExecutor | None = None
    state_store: StateStore | None = None
    try:
        for index, node_id in enumerate(("worker-a", "worker-b")):
            worker_repo = tmp_path / f"retry-worker-repo-{index}"
            clone = subprocess.run(
                [
                    "git",
                    "clone",
                    "--no-hardlinks",
                    str(integration_repo),
                    str(worker_repo),
                ],
                capture_output=True,
                text=True,
                shell=False,
                check=False,
            )
            assert clone.returncode == 0, clone.stderr
            _git(["config", "user.name", f"Retry Worker {index}"], cwd=worker_repo)
            _git(
                ["config", "user.email", f"retry-worker-{index}@example.test"],
                cwd=worker_repo,
            )
            port = _free_port()
            node = WorkerNodeConfig(node_id, f"http://127.0.0.1:{port}")
            nodes.append(node)
            processes[node_id] = _start_service(
                python_bin=python_bin,
                repo_root=worker_repo,
                repo_id=str(integration_repo.resolve()),
                worker_script=worker_repo
                / "orchestrator"
                / "scripts"
                / "fake_worker.py",
                service_dir=tmp_path / f"retry-service-{index}",
                port=port,
            )

        config_base = tmp_path / "retry-coordinator-config"
        config_base.mkdir()
        config = Config(
            paths=PathsConfig(assignment_db=Path("./data/worker-assignments.db")),
            execution=ExecutionConfig(
                executor="distributed",
                nodes=nodes,
                remote_request_timeout_s=3.0,
                remote_poll_interval_s=0.05,
                remote_recovery_deadline_s=10.0,
                remote_max_backoff_s=0.2,
                worker_timeout_s=30.0,
            ),
        )
        worktrees = WorktreeManager(
            integration_repo, tmp_path / "retry-coordinator-workspaces"
        )
        executor = cast(
            DistributedExecutor,
            build_executor(
                config, worktrees, integration_repo, config_base=config_base
            ),
        )
        state_store = StateStore(tmp_path / "retry-manager.db")
        state_store.init_schema()
        parent = Task(
            id="manager-cross-node-retry-e2e",
            parent_id=None,
            level=1,
            goal="retry a failing worker on a different service without losing its work",
            deliverable="both attempt outputs are preserved and merged",
            dependencies=[],
            status="pending",
            assigned_to=None,
        )
        state_store.save_task(parent)

        def resolve_review(task_id: str, attempt: int, retry: bool) -> None:
            if retry:
                previous = executor._assignments.get_for_request(
                    executor.repo_id, task_id, attempt
                )
                assert previous is not None
                assert previous.state == "failed"
                assert previous.result is not None
                assert previous.result.commit_sha is not None
                _stop_service(processes[previous.node_id])
            executor.resolve_review(task_id, attempt, retry)

        try:
            graph = build_graph(
                store=state_store,
                worktrees=worktrees,
                executor=executor,
                repo_id=executor.repo_id,
                base_sha_provider=worktrees.head_sha,
                worker_timeout_s=30.0,
                decomposer=StaticDecomposer(
                    ["create a module and preserve it while repairing the test failure"]
                ),
                retry_policy=RetryPolicy(
                    max_worker_retries=1, max_manager_escalations=0
                ),
                test_command=[python_bin, "-m", "pytest", "-q"],
                max_workers=1,
                review_resolver=resolve_review,
            )
            result = asyncio.run(
                asyncio.wait_for(
                    graph.ainvoke({"manager_task": parent.model_dump()}), timeout=120
                )
            )
            task_ids = list(result["attempts"])
            assert len(task_ids) == 1
            task_id = task_ids[0]
            assert result["attempts"][task_id] == 2
            assert result["final_status"] == "review"
            assert result["merged"] == [task_id]

            first = executor._assignments.get_for_request(executor.repo_id, task_id, 1)
            second = executor._assignments.get_for_request(executor.repo_id, task_id, 2)
            assert first is not None and first.state == "failed"
            assert first.result is not None and first.result.commit_sha is not None
            assert second is not None and second.state == "succeeded"
            assert second.result is not None and second.result.commit_sha is not None
            assert first.node_id != second.node_id
            _git(
                [
                    "merge-base",
                    "--is-ancestor",
                    first.result.commit_sha,
                    second.result.commit_sha,
                ],
                cwd=integration_repo,
            )
            assert len(list(integration_repo.glob("module_*.py"))) == 2
            report = state_store.latest_report(task_id)
            assert report is not None and report.tests_passed
        finally:
            executor.shutdown()
            state_store.close()
    finally:
        for process in processes.values():
            _stop_service(process)
