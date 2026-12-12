"""Real-cluster Kubernetes E2E tests (ANC-11), opt-in via CODEFURY_K8S_E2E=1.

Exercises the full Manager flow: PostgreSQL-backed DistributedExecutor
with transactional outbox -> Worker Service -> Kubernetes Job on kind ->
verified bundle import -> Manager review/merge -> resource cleanup.
Requires a kind cluster named ``codefury`` with the worker image loaded
and TEST_POSTGRES_DSN pointing at a reachable PostgreSQL.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sqlite3
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
import yaml

from orchestrator.config_models import WorkerNodeConfig
from orchestrator.contracts import Task
from orchestrator.execution.distributed_executor import DistributedExecutor
from orchestrator.execution.executor import (
    ExecutionOutcomeUnknownError,
    ExecutionRequest,
)
from orchestrator.execution.integration_gate import IntegrationGate
from orchestrator.execution.kubernetes_client import KubectlClient
from orchestrator.execution.postgres_assignment_store import PostgresAssignmentStore
from orchestrator.execution.postgres_dispatch_outbox import PostgresDispatchOutbox
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.governance.retry_policy import RetryPolicy
from orchestrator.graph.dag_driver import DependencyScheduleDriver
from orchestrator.graph.dependency_scheduler import DependencyScheduler
from orchestrator.graph.worker_node import make_worker_runner
from orchestrator.memory.postgres_store import PostgresStateStore

psycopg = pytest.importorskip("psycopg")
from psycopg import sql  # noqa: E402
from psycopg.conninfo import conninfo_to_dict, make_conninfo  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTEXT = "kind-codefury"
NAMESPACE = "codefury-workers"
IMAGE = "codefury-worker:anc11"

DSN = os.environ.get("TEST_POSTGRES_DSN")
pytestmark = [
    pytest.mark.kubernetes,
    pytest.mark.skipif(
        os.environ.get("CODEFURY_K8S_E2E") != "1",
        reason="set CODEFURY_K8S_E2E=1 to run real-cluster Kubernetes tests",
    ),
    pytest.mark.skipif(not DSN, reason="TEST_POSTGRES_DSN is not configured"),
]

SLEEP_SCRIPT = (
    "import time\nfrom pathlib import Path\n"
    "time.sleep(90)\n"
    "Path('output.txt').write_text('slow done')\n"
)


def _wait_until(ready: Callable[[], bool], message: str, timeout_s: float = 120) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if ready():
            return
        time.sleep(0.5)
    pytest.fail(message)


def _git(args: list[str], cwd: Path) -> str:
    proc = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, shell=False)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


@pytest.fixture
def cluster_ok() -> KubectlClient:
    client = KubectlClient(context=CONTEXT, namespace=NAMESPACE, timeout_s=15)
    try:
        namespace = client.get("namespace", NAMESPACE)
    except Exception as exc:  # noqa: BLE001 - converted to skip below
        pytest.skip(f"Kubernetes cluster not reachable: {exc}")
    if namespace is None:
        pytest.skip(f"namespace {NAMESPACE} not applied; see deploy/kubernetes/README.md")
    if client.get("storageclass", "standard") is None:
        pytest.skip("kind 'standard' StorageClass not found")
    return client


@pytest.fixture
def pg_env():
    schema = f"anc11_{uuid4().hex}"
    with psycopg.connect(DSN, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    base = conninfo_to_dict(DSN)
    base.pop("options", None)
    state_dsn = make_conninfo(**base, options=f"-c search_path={schema}")
    assignments = PostgresAssignmentStore(DSN, schema=schema)
    state = PostgresStateStore(state_dsn)
    state.init_schema()
    try:
        yield schema, assignments, PostgresDispatchOutbox(assignments), state
    finally:
        assignments.close()
        state.close()
        with psycopg.connect(DSN, autocommit=True) as connection:
            connection.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema))
            )


def _service_config(tmp_path: Path, worker_command: list[str]) -> Path:
    config = tmp_path / "worker.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "execution": {
                    "runtime": "kubernetes",
                    "kubernetes": {
                        "context": CONTEXT,
                        "namespace": NAMESPACE,
                        "image": IMAGE,
                        "storage_class": "standard",
                        "workspace_size": "1Gi",
                        "cpu_request": "250m",
                        "cpu_limit": "1",
                        "memory_request": "256Mi",
                        "memory_limit": "1Gi",
                        "poll_interval_s": 1,
                        "api_timeout_s": 15,
                    },
                    "worker_command": worker_command,
                    "worker_timeout_s": 600,
                },
                "paths": {
                    "workspaces": str(tmp_path / "service-workspaces"),
                    "execution_db": str(tmp_path / "service-exec.db"),
                },
            }
        ),
        encoding="utf-8",
    )
    return config


@contextmanager
def _service(client: httpx.Client, python_bin: str, repo: Path, config: Path) -> Iterator[subprocess.Popen]:
    log_path = config.with_suffix(".log")
    with log_path.open("w+", encoding="utf-8") as log:
        with subprocess.Popen(
            [
                python_bin, "-m", "orchestrator.execution.worker_service",
                "--repo-root", str(repo),
                "--repo-id", str(repo.resolve()),
                "--config", str(config),
                "--port", str(client.base_url.port),
            ],
            cwd=PROJECT_ROOT / "orchestrator",
            stdout=log,
            stderr=subprocess.STDOUT,
        ) as process:
            def healthy() -> bool:
                if process.poll() is not None:
                    log.seek(0)
                    pytest.fail(f"Worker Service exited before startup:\n{log.read()}")
                try:
                    response = client.get("/health")
                except httpx.TransportError:
                    return False
                if response.status_code != 200:
                    return False
                client.headers["X-CodeFury-Service-ID"] = response.json()["service_id"]
                return response.json().get("supported_runtimes") == ["kubernetes"]

            try:
                _wait_until(healthy, "Worker Service (kubernetes) did not become healthy", timeout_s=60)
                yield process
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=10)


@pytest.fixture
def service_url() -> Iterator[str]:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    yield f"http://127.0.0.1:{port}"


def _executor(tmp_path: Path, repo: Path, url: str, assignments, outbox) -> DistributedExecutor:
    worktrees = WorktreeManager(repo, tmp_path / "coord-workspaces")
    return DistributedExecutor(
        nodes=(WorkerNodeConfig("worker-a", url),),
        worktrees=worktrees,
        repo_id=str(repo.resolve()),
        runtime="kubernetes",
        assignment_db=tmp_path / "assignments.db",
        assignment_store=assignments,
        owns_assignment_store=False,
        dispatch_outbox=outbox,
        dispatcher_id=f"e2e-{uuid4().hex[:8]}",
        health_timeout_s=5,
        worker_timeout_s=600,
        request_timeout_s=15,
        poll_interval_s=0.5,
    )


def _repo(tmp_path: Path, git_init) -> tuple[Path, WorktreeManager, str]:
    repo = tmp_path / "repo"
    git_init(repo)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(["add", "README.md"], cwd=repo)
    _git(["commit", "-m", "base"], cwd=repo)
    return repo, WorktreeManager(repo, tmp_path / "workspaces"), _git(["rev-parse", "HEAD"], cwd=repo)


def _task(task_id: str, dependencies: list[str] | None = None) -> Task:
    return Task(
        id=task_id,
        parent_id="parent",
        level=0,
        goal=f"goal for {task_id}",
        deliverable="a module file",
        dependencies=list(dependencies or []),
        status="pending",
    )


def _assert_cluster_clean(client: KubectlClient) -> None:
    _wait_until(lambda: client.list("jobs") == [], "Kubernetes Jobs leaked", timeout_s=180)
    assert client.list("persistentvolumeclaim") == []
    # DaemonSet cache Pods are infrastructure, not execution leftovers.
    pods = [
        p
        for p in client.list("pods")
        if not p.get("metadata", {}).get("deletionTimestamp")
        and ((p.get("metadata") or {}).get("labels") or {}).get("app")
        != "codefury-git-cache"
    ]
    assert pods == []


def _job_names(client: KubectlClient) -> set[str]:
    return {
        str((j.get("metadata") or {}).get("name") or "")
        for j in client.list("jobs")
    }


def _new_jobs(client: KubectlClient, before: set[str]) -> list[dict]:
    return [
        j
        for j in client.list("jobs")
        if str((j.get("metadata") or {}).get("name") or "") not in before
    ]


def _request(repo: Path, base_sha: str, task_id: str, attempt: int = 1) -> ExecutionRequest:
    return ExecutionRequest(
        repo_id=str(repo.resolve()),
        task_id=task_id,
        attempt=attempt,
        base_sha=base_sha,
        prompt=f"do {task_id}",
        test_command=("python", "-c", "pass"),
        worker_timeout_s=600,
        test_timeout_s=60,
        commit_message=f"worker({task_id}): do it",
    )


def test_manager_flow_merges_and_cleans_up(
    cluster_ok, pg_env, tmp_path: Path, git_init, python_bin: str, service_url: str
) -> None:
    _schema, assignments, outbox, state = pg_env
    repo, worktrees, _base = _repo(tmp_path, git_init)
    client = cluster_ok
    unrelated = client.apply(
        {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {"name": "unrelated-keep", "namespace": NAMESPACE},
            "data": {"keep": "me"},
        }
    )
    assert unrelated.returncode == 0
    config = _service_config(tmp_path, ["python", "/opt/codefury/fake_worker.py"])
    executor = _executor(tmp_path, repo, service_url, assignments, outbox)
    runner = make_worker_runner(
        store=state,  # type: ignore[arg-type]
        executor=executor,
        repo_id=str(repo.resolve()),
        base_sha_provider=worktrees.head_sha,
        worker_timeout_s=600,
        test_command=[python_bin, "-c", "pass"],
        max_workers=2,
    )
    task = _task("k8s-task")
    state.save_task(task)
    driver = DependencyScheduleDriver(
        DependencyScheduler([task]),
        runner,
        store=state,  # type: ignore[arg-type]
        worktrees=worktrees,
        retry_policy=RetryPolicy(max_worker_retries=2),
        base_sha_provider=worktrees.head_sha,
        review_resolver=executor.resolve_review,
        integration=IntegrationGate(repo, [python_bin, "-c", "pass"]),
    )
    try:
        with httpx.Client(base_url=service_url, timeout=5, trust_env=False) as http:
            with _service(http, python_bin, repo, config):
                result = asyncio.run(driver.run())
    finally:
        executor.shutdown()
    assert result.merged == ["k8s-task"], result.blockers
    assert list(repo.glob("module_*.py")), "merged worker file missing from repo"
    event = outbox.event_for_request(
        _request(repo, _base, "k8s-task")
    )
    assert event is not None and event.state == "ACKNOWLEDGED"
    assert event.remote_execution_id
    _assert_cluster_clean(client)
    kept = client.get("configmap", "unrelated-keep")
    assert kept is not None and kept.get("data", {}).get("keep") == "me"
    client.delete("configmap", "unrelated-keep")


def test_dependent_gets_post_merge_base_and_failed_task_not_merged(
    cluster_ok, pg_env, tmp_path: Path, git_init, python_bin: str, service_url: str
) -> None:
    _schema, assignments, outbox, state = pg_env
    repo, worktrees, base_sha = _repo(tmp_path, git_init)
    config = _service_config(tmp_path, ["python", "/opt/codefury/fake_worker.py"])
    executor = _executor(tmp_path, repo, service_url, assignments, outbox)
    runner = make_worker_runner(
        store=state,  # type: ignore[arg-type]
        executor=executor,
        repo_id=str(repo.resolve()),
        base_sha_provider=worktrees.head_sha,
        worker_timeout_s=600,
        test_command=[python_bin, "-c", "pass"],
        max_workers=2,
    )
    task_a = _task("dep-a")
    task_b = _task("dep-b", ["dep-a"])
    for task in (task_a, task_b):
        state.save_task(task)
    driver = DependencyScheduleDriver(
        DependencyScheduler([task_a, task_b]),
        runner,
        store=state,  # type: ignore[arg-type]
        worktrees=worktrees,
        retry_policy=RetryPolicy(max_worker_retries=2),
        base_sha_provider=worktrees.head_sha,
        review_resolver=executor.resolve_review,
        integration=IntegrationGate(repo, [python_bin, "-c", "pass"]),
    )
    try:
        with httpx.Client(base_url=service_url, timeout=5, trust_env=False) as http:
            with _service(http, python_bin, repo, config):
                result = asyncio.run(driver.run())
    finally:
        executor.shutdown()
    assert set(result.merged) == {"dep-a", "dep-b"}, result.blockers
    assert len(list(repo.glob("module_*.py"))) >= 2
    probe = _request(repo, base_sha, "dep-b")
    event_b = outbox.event_for_request(probe)
    assert event_b is not None
    payload_b = json.loads(event_b.immutable_payload)
    assert payload_b["base_sha"] != base_sha, "dependent did not receive post-merge base"
    _git(["merge-base", "--is-ancestor", payload_b["base_sha"], "HEAD"], cwd=repo)
    _assert_cluster_clean(cluster_ok)


def test_failed_tests_prevent_merge(
    cluster_ok, pg_env, tmp_path: Path, git_init, python_bin: str, service_url: str
) -> None:
    _schema, assignments, outbox, state = pg_env
    repo, worktrees, _base = _repo(tmp_path, git_init)
    head_before = worktrees.head_sha()
    config = _service_config(tmp_path, ["python", "/opt/codefury/fake_worker.py"])
    executor = _executor(tmp_path, repo, service_url, assignments, outbox)
    runner = make_worker_runner(
        store=state,  # type: ignore[arg-type]
        executor=executor,
        repo_id=str(repo.resolve()),
        base_sha_provider=worktrees.head_sha,
        worker_timeout_s=600,
        test_command=[python_bin, "-c", "import sys; sys.exit(3)"],
        max_workers=1,
    )
    task = _task("fail-task")
    state.save_task(task)
    driver = DependencyScheduleDriver(
        DependencyScheduler([task]),
        runner,
        store=state,  # type: ignore[arg-type]
        worktrees=worktrees,
        retry_policy=RetryPolicy(max_worker_retries=0),
        base_sha_provider=worktrees.head_sha,
        review_resolver=executor.resolve_review,
        integration=IntegrationGate(repo, [python_bin, "-c", "import sys; sys.exit(3)"]),
    )
    try:
        with httpx.Client(base_url=service_url, timeout=5, trust_env=False) as http:
            with _service(http, python_bin, repo, config):
                result = asyncio.run(driver.run())
    finally:
        executor.shutdown()
    assert result.merged == []
    assert "fail-task" in result.failed
    assert worktrees.head_sha() == head_before
    _assert_cluster_clean(cluster_ok)


def test_three_concurrent_jobs_each_private_workspace(
    cluster_ok, pg_env, tmp_path: Path, git_init, python_bin: str, service_url: str
) -> None:
    _schema, assignments, outbox, _state = pg_env
    repo, _worktrees, base_sha = _repo(tmp_path, git_init)
    config = _service_config(tmp_path, ["python", "-c", SLEEP_SCRIPT])
    executor = _executor(tmp_path, repo, service_url, assignments, outbox)
    requests = [_request(repo, base_sha, f"conc-{i}") for i in range(3)]
    results: list = []
    errors: list[BaseException] = []

    def run_one(req: ExecutionRequest) -> None:
        try:
            handle = executor.submit(req)
            results.append(executor.wait(handle))
        except BaseException as exc:  # noqa: BLE001 - asserted below
            errors.append(exc)

    try:
        with httpx.Client(base_url=service_url, timeout=5, trust_env=False) as http:
            with _service(http, python_bin, repo, config):
                before = _job_names(cluster_ok)
                threads = [threading.Thread(target=run_one, args=(r,)) for r in requests]
                for t in threads:
                    t.start()
                _wait_until(
                    lambda: len(_new_jobs(cluster_ok, before)) == 3,
                    f"three concurrent Jobs never coexisted (errors={errors!r})",
                    timeout_s=600,
                )
                new_names = {
                    str((j.get("metadata") or {}).get("name") or "")
                    for j in _new_jobs(cluster_ok, before)
                }
                pods = [
                    pod
                    for pod in cluster_ok.list("pods")
                    if ((pod.get("metadata") or {}).get("labels") or {}).get("job-name")
                    in new_names
                ]
                assert len(pods) == 3
                for t in threads:
                    t.join(timeout=600)
    finally:
        executor.shutdown()
    assert errors == [], errors
    assert [r.state for r in results] == ["succeeded"] * 3
    assert len({r.commit_sha for r in results}) == 3
    _assert_cluster_clean(cluster_ok)


def test_duplicate_submission_creates_one_kubernetes_job(
    cluster_ok, pg_env, tmp_path: Path, git_init, python_bin: str, service_url: str
) -> None:
    _schema, assignments, outbox, _state = pg_env
    repo, _worktrees, base_sha = _repo(tmp_path, git_init)
    config = _service_config(tmp_path, ["python", "-c", SLEEP_SCRIPT])
    executor = _executor(tmp_path, repo, service_url, assignments, outbox)
    request = _request(repo, base_sha, "dup-task")
    handles: list = []

    def submit() -> None:
        # The losing coordinator sees CLAIMED while the winner delivers;
        # retrying the idempotent submit converges on the same handle.
        for _ in range(600):
            try:
                handles.append(executor.submit(request))
                return
            except ExecutionOutcomeUnknownError:
                time.sleep(1)

    try:
        with httpx.Client(base_url=service_url, timeout=5, trust_env=False) as http:
            with _service(http, python_bin, repo, config):
                before = _job_names(cluster_ok)
                threads = [threading.Thread(target=submit) for _ in range(2)]
                for t in threads:
                    t.start()
                _wait_until(
                    lambda: len(_new_jobs(cluster_ok, before)) >= 1,
                    "Job never appeared",
                    timeout_s=600,
                )
                for t in threads:
                    t.join(timeout=120)
                time.sleep(3)
                assert len(_new_jobs(cluster_ok, before)) == 1
                result = executor.wait(handles[0])
    finally:
        executor.shutdown()
    assert len(handles) == 2 and handles[0] == handles[1]
    assert result.state == "succeeded"
    db = sqlite3.connect(tmp_path / "service-exec.db")
    try:
        rows = db.execute(
            "SELECT COUNT(*) FROM executions WHERE task_id='dup-task'"
        ).fetchone()[0]
    finally:
        db.close()
    assert rows == 1
    _assert_cluster_clean(cluster_ok)


def test_service_restart_fences_running_job(
    cluster_ok, pg_env, tmp_path: Path, git_init, python_bin: str, service_url: str
) -> None:
    _schema, assignments, outbox, _state = pg_env
    repo, _worktrees, base_sha = _repo(tmp_path, git_init)
    config = _service_config(tmp_path, ["python", "-c", SLEEP_SCRIPT])
    executor = _executor(tmp_path, repo, service_url, assignments, outbox)
    request = _request(repo, base_sha, "restart-task")
    handle_box: list = []

    def submit_and_wait() -> None:
        try:
            handle_box.append(executor.submit(request))
            executor.wait(handle_box[0])
        except BaseException:
            pass

    try:
        with httpx.Client(base_url=service_url, timeout=5, trust_env=False) as http:
            before = _job_names(cluster_ok)
            with _service(http, python_bin, repo, config) as process:
                worker = threading.Thread(target=submit_and_wait, daemon=True)
                worker.start()
                _wait_until(
                    lambda: len(_new_jobs(cluster_ok, before)) == 1,
                    "Job never started before restart",
                    timeout_s=600,
                )
                process.kill()
                process.wait(timeout=10)
            # Restart the Worker Service against the same durable journal:
            # startup reconciliation must fence the running execution and
            # remove its Job/PVC instead of creating a replacement Job.
            with _service(http, python_bin, repo, config):
                _wait_until(
                    lambda: _new_jobs(cluster_ok, before) == [],
                    "restarted service did not fence the orphaned Job",
                    timeout_s=240,
                )
                db = sqlite3.connect(tmp_path / "service-exec.db")
                try:
                    state = db.execute(
                        "SELECT state FROM executions WHERE task_id='restart-task'"
                    ).fetchone()[0]
                finally:
                    db.close()
                assert state not in ("running", "queued")
                # Resubmission adopts the stored terminal execution; no new Job.
                handle = executor.submit(request)
                assert executor.wait(handle).state != "succeeded"
                assert _new_jobs(cluster_ok, before) == []
    finally:
        executor.shutdown()
    _assert_cluster_clean(cluster_ok)


def test_worker_pod_egress_is_blocked_or_documented_unenforced(
    cluster_ok, tmp_path: Path
) -> None:
    """Probe egress from a worker-class pod; kindnet does not enforce
    NetworkPolicy, so an unenforced cluster records an explicit skip
    rather than silently assuming isolation."""
    policies = cluster_ok.list("networkpolicy")
    assert {p["metadata"]["name"] for p in policies} >= {
        "codefury-workers-default-deny",
        "codefury-workers-allow-dns-egress",
    }
    pod_name = f"egress-probe-{uuid4().hex[:8]}"
    manifest = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": pod_name,
            "namespace": NAMESPACE,
            "labels": {"io.codefury.managed": "true", "app": "egress-probe"},
        },
        "spec": {
            "serviceAccountName": "codefury-worker",
            "automountServiceAccountToken": False,
            "restartPolicy": "Never",
            "containers": [
                {
                    "name": "probe",
                    "image": "busybox:1.36",
                    "imagePullPolicy": "IfNotPresent",
                    "command": [
                        "wget",
                        "-T",
                        "5",
                        "-O",
                        "/dev/null",
                        "http://10.255.255.1:81/",
                    ],
                }
            ],
        },
    }
    try:
        cluster_ok.apply(manifest)
        try:
            cluster_ok.wait("pod", pod_name, "Running", timeout_s=120)
        except Exception:
            pytest.skip("probe Pod could not start (image pull unavailable?)")
        deadline = time.monotonic() + 60
        phase = ""
        while time.monotonic() < deadline:
            pod = cluster_ok.get("pod", pod_name)
            phase = str((pod or {}).get("status", {}).get("phase") or "")
            if phase in {"Succeeded", "Failed"}:
                break
            time.sleep(0.5)
        if phase == "Succeeded":
            pytest.skip(
                "cluster CNI does not enforce NetworkPolicy (kindnet): "
                "egress probe succeeded; deny-by-default policy is applied "
                "but unenforced in this environment"
            )
        assert phase == "Failed", f"egress probe ended in phase {phase!r}"
    finally:
        cluster_ok.delete("pod", pod_name)
