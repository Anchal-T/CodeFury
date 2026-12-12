"""End-to-end proof: a separate Worker Service runs and commits a Manager task."""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import httpx
import pytest

from orchestrator import telemetry
from orchestrator.config import Config, ExecutionConfig
from orchestrator.contracts import Task
from orchestrator.execution.build_executor import build_executor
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
        ["git", *args], cwd=str(cwd), capture_output=True, text=True, shell=False
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def _free_port() -> int:
    with socket.socket() as server_socket:
        server_socket.bind(("127.0.0.1", 0))
        return int(server_socket.getsockname()[1])


def _wait_for_service(process: subprocess.Popen[str], url: str) -> None:
    deadline = time.monotonic() + 15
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
    pytest.fail("Worker Service did not become healthy")


def _start_service(
    *,
    python_bin: str,
    repo_root: Path,
    repo_id: str,
    worker_script: Path,
    config_path: Path,
    port: int,
    retry: bool = False,
) -> subprocess.Popen[str]:
    config_path.write_text(
        "execution:\n"
        "  harness: cli\n"
        f"  worker_command: [{python_bin!r}, {str(worker_script)!r}]\n"
        "  worker_timeout_s: 30\n"
        "concurrency:\n"
        "  max_workers: 2\n"
        f"paths:\n  workspaces: {str(config_path.parent / 'worker-workspaces')!r}\n",
        encoding="utf-8",
    )
    service_env = os.environ.copy()
    for key in (
        "FAKE_WORKER_FAIL",
        "FAKE_WORKER_FAIL_UNTIL_FEEDBACK",
        "FAKE_WORKER_SLEEP_S",
        "FAKE_WORKER_TARGET",
        "FAKE_WORKER_CONTENT",
    ):
        service_env.pop(key, None)
    if retry:
        service_env["FAKE_WORKER_FAIL_UNTIL_FEEDBACK"] = "1"
    service_env["FAKE_WORKER_TARGET"] = "generated.txt"
    service_env["FAKE_WORKER_CONTENT"] = "remote"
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


@pytest.mark.parametrize("tests_pass", [True, False])
def test_manager_runs_remote_worker_and_only_merges_passing_commit(
    tmp_path: Path,
    git_init,
    python_bin: str,
    tests_pass: bool,
) -> None:
    _exercise_remote(tmp_path, git_init, python_bin, tests_pass)


def _exercise_remote(tmp_path, git_init, python_bin, tests_pass, *, metrics_port=None):
    integration_repo = tmp_path / "integration-repo"
    integration_repo.mkdir()
    git_init(integration_repo)
    (integration_repo / "tests").mkdir()
    assertion = (
        "assert 'remote' in Path('generated.txt').read_text()"
        if tests_pass
        else "assert Path('never-created.txt').exists()"
    )
    (integration_repo / "tests" / "test_remote_output.py").write_text(
        "from pathlib import Path\n\n"
        "def test_worker_output_exists():\n"
        f"    {assertion}\n",
        encoding="utf-8",
    )
    fake_worker_script = (
        integration_repo / "orchestrator" / "scripts" / "fake_worker.py"
    )
    fake_worker_script.parent.mkdir(parents=True)
    fake_worker_script.write_text(
        FAKE_WORKER.read_text(encoding="utf-8"), encoding="utf-8"
    )
    _git(["add", "-A"], cwd=integration_repo)
    _git(["commit", "-m", "initial tests"], cwd=integration_repo)

    worker_repo = tmp_path / "worker-repo"
    clone = subprocess.run(
        ["git", "clone", "--no-hardlinks", str(integration_repo), str(worker_repo)],
        capture_output=True,
        text=True,
        shell=False,
    )
    assert clone.returncode == 0, clone.stderr
    _git(["config", "user.name", "Worker Test"], cwd=worker_repo)
    _git(["config", "user.email", "worker-test@example.com"], cwd=worker_repo)

    config_path = tmp_path / "worker-config.yaml"
    port = _free_port()
    process = _start_service(
        python_bin=python_bin,
        repo_root=worker_repo,
        repo_id=str(integration_repo.resolve()),
        worker_script=worker_repo / "orchestrator" / "scripts" / "fake_worker.py",
        config_path=config_path,
        port=port,
        retry=metrics_port is not None,
    )

    worktrees = WorktreeManager(integration_repo, tmp_path / "orchestrator-workspaces")
    executor_config = Config(
        execution=ExecutionConfig(
            executor="remote",
            remote_url=f"http://127.0.0.1:{port}",
            remote_request_timeout_s=2.0,
            remote_poll_interval_s=0.05,
            worker_timeout_s=30.0,
        )
    )
    executor = build_executor(executor_config, worktrees, integration_repo)
    store = StateStore(tmp_path / "orchestrator.db")
    store.init_schema()
    parent = Task(
        id="manager-remote",
        parent_id=None,
        level=1,
        goal="generate a file from an independent worker process",
        deliverable="generated.txt is reviewed and merged",
        dependencies=[],
        status="pending",
        assigned_to=None,
    )
    store.save_task(parent)

    try:
        graph = build_graph(
            store=store,
            worktrees=worktrees,
            executor=executor,
            repo_id=executor.repo_id,
            base_sha_provider=worktrees.head_sha,
            worker_timeout_s=30.0,
            decomposer=StaticDecomposer(["create generated.txt with private-input-marker"]),
            retry_policy=RetryPolicy(
                max_worker_retries=int(metrics_port is not None), max_manager_escalations=0
            ),
            test_command=[python_bin, "-m", "pytest", "-q"],
            max_workers=1,
            review_resolver=executor.resolve_review,
        )
        result = asyncio.run(
            asyncio.wait_for(
                graph.ainvoke({"manager_task": parent.model_dump()}), timeout=45
            )
        )
        task_id = next(iter(result["attempts"]))
        worker_report = store.latest_report(task_id)
        assert worker_report is not None
        assert worker_report.commit_sha is not None
        assert (
            _git(
                ["rev-parse", f"refs/heads/{worker_report.diff_ref}"],
                cwd=integration_repo,
            ).strip()
            == worker_report.commit_sha
        )
        if tests_pass:
            assert result["final_status"] == "review"
            assert result["merged"] == [task_id]
            assert "remote" in (integration_repo / "generated.txt").read_text(
                encoding="utf-8"
            )
            assert worker_report.tests_passed is True
            assert "tests passed" in worker_report.summary
        else:
            assert result["final_status"] == "failed"
            assert result["merged"] == []
            assert not (integration_repo / "generated.txt").exists()
            assert worker_report.tests_passed is False
        if metrics_port is not None:
            assert result["attempts"][task_id] == 2
            return httpx.get(f"http://127.0.0.1:{metrics_port}/metrics").text
    finally:
        executor.shutdown()
        store.close()
        _stop_service(process)


def test_trace_crosses_service_retry_and_merge(tmp_path, git_init, python_bin, monkeypatch):
    pytest.importorskip("prometheus_client")
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceRequest,
    )

    spans = []

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            request = ExportTraceServiceRequest.FromString(data)
            for service in request.resource_spans:
                for scope in service.scope_spans:
                    spans.extend(scope.spans)
            self.send_response(200)
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), Collector) as server:
        serving = Thread(target=server.serve_forever, daemon=True)
        serving.start()
        monkeypatch.setenv("CODEFURY_TELEMETRY", "1")
        monkeypatch.setenv("CODEFURY_METRICS_PORT", "0")
        monkeypatch.setenv("OTEL_BSP_SCHEDULE_DELAY", "50")
        monkeypatch.setenv("OTEL_TRACES_SAMPLER", "parentbased_always_on")
        monkeypatch.setenv(
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
            f"http://127.0.0.1:{server.server_port}/v1/traces",
        )
        try:
            telemetry.start("coordinator")
            port = _free_port()
            monkeypatch.setenv("CODEFURY_METRICS_PORT", str(port))
            metrics = _exercise_remote(tmp_path, git_init, python_bin, True, metrics_port=port)
        finally:
            telemetry.stop()
            server.shutdown()
            serving.join(timeout=3)

    assert 'codefury_executions_total{outcome="failed"} 1.0' in metrics
    assert 'codefury_executions_total{outcome="succeeded"} 1.0' in metrics
    assert "codefury_active_workers 0.0" in metrics
    assert "codefury_queue_wait_seconds_count 2.0" in metrics
    assert len({span.trace_id for span in spans}) == 1
    parents = {span.span_id: span.name for span in spans}
    for child, parent in [
        ("dispatch", "manager.run"), ("worker.accept", "dispatch"),
        ("worker.execute", "worker.accept"), ("worker.prepare", "worker.execute"),
        ("artifacts.publish", "worker.execute"),
        ("manager.review", "manager.run"), ("manager.merge", "manager.review"),
    ]:
        edges = [parents[s.parent_span_id] for s in spans if s.name == child]
        assert edges == [parent] * (1 if child == "manager.merge" else 2)
    assert {s.status.code for s in spans if s.name == "worker.execute"} == {0, 2}
    assert "private-input-marker" not in str(spans) + metrics
    assert "manager-remote" not in str(spans) + metrics
