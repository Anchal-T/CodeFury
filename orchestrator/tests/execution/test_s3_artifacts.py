"""Opt-in integration: real loopback S3, supervisor, SQLite and two Git clones."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
import uvicorn
from kubernetes_test_support import SUPERVISOR_ARGV, FakeClient
from local_executor_support import _git, make_request

from orchestrator.config_models import KubernetesRuntimeConfig
from orchestrator.execution.artifacts import ArtifactError
from orchestrator.execution.execution_store import ExecutionStore
from orchestrator.execution.executor import ExecutionOutcomeUnknownError
from orchestrator.execution.kubernetes_client import KubernetesError
from orchestrator.execution.kubernetes_runtime import KubernetesRuntime
from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.remote_executor import RemoteExecutor
from orchestrator.execution.s3_artifacts import S3Artifacts, StorageUnavailable
from orchestrator.execution.staged_result import decode_staged
from orchestrator.execution.worker_service import create_app
from orchestrator.execution.worktree_manager import WorktreeManager


@pytest.fixture
def shared(monkeypatch, tmp_path):
    server = pytest.importorskip("moto.server").ThreadedMotoServer(
        ip_address="127.0.0.1", port=0, verbose=False
    )
    server.start()
    try:
        _, port = server.get_host_and_port()
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
        monkeypatch.setenv("CODEFURY_S3_ENDPOINT", f"http://127.0.0.1:{port}")
        monkeypatch.setenv("CODEFURY_S3_BUCKET", "codefury-tests")
        with ExecutionStore(tmp_path / "service.db") as store:
            artifacts = S3Artifacts.configured(store.service_id)
            artifacts.client.create_bucket(Bucket=artifacts.bucket)
            yield store, artifacts
    finally:
        server.stop()


class Runner:
    timeout = 10.0

    def build_args(self, prompt):
        script = "from pathlib import Path; Path('out').write_text('done'); print('worker ok')"
        return [sys.executable, "-c", script]


class Pod(FakeClient):
    """Replace only kubectl. Launch the shipped worker on a disposable checkout."""

    def __init__(self, root, store):
        super().__init__()
        self.root = root
        self.store = store
        self.invocations = 0
        self.kill = False
        self.delete_states = []

    def exec(self, pod, argv, **kwargs):
        if list(argv[:2]) == ["python", "-c"]:
            self.config = json.loads(kwargs["input_bytes"])
        if list(argv) == SUPERVISOR_ARGV:
            self.invocations += 1
            script = Path(__file__).resolve().parents[3] / "docker" / "worker_runtime.py"
            config = self.root / "config.json"
            self.config["test_command"][0] = sys.executable
            if self.kill:
                self.config["worker_args"] = [
                    sys.executable,
                    "-c",
                    "from pathlib import Path; import time; Path('started').touch(); time.sleep(.3)",
                ]
            config.write_text(json.dumps(self.config))
            command = (
                "import runpy; from pathlib import Path; import sys; "
                "run=runpy.run_path(sys.argv[1])['run']; "
                "run.__globals__.update(WORKSPACE=Path('pod').resolve(), "
                "BUNDLE_PATH=Path('transfer.bundle').resolve()); "
                "run(Path('config.json'))"
            )
            env = {
                k: v for k, v in os.environ.items() if not k.startswith(("AWS_", "CODEFURY_"))
            }
            with subprocess.Popen(
                [sys.executable, "-c", command, str(script)], cwd=self.root, env=env
            ) as proc:
                if self.kill:
                    deadline = time.monotonic() + 5
                    while not (self.root / "pod" / "started").exists():
                        assert time.monotonic() < deadline
                        time.sleep(0.01)
                    proc.kill()
                code = proc.wait(15)
                assert (code != 0) == self.kill
            # Lose the Pod and exec response, with or without an uploaded result.
            self.objects.pop(("Pod", pod))
            raise KubernetesError("Pod vanished")
        return super().exec(pod, argv, **kwargs)

    def delete(self, *args, **kwargs):
        (row,) = self.store.executions()
        self.delete_states.append((row.state, row.artifact_path, row.cleanup_pending))
        return super().delete(*args, **kwargs)


@pytest.fixture
def system(shared, tmp_path, git_init):
    store, artifacts = shared
    manager = tmp_path / "manager"
    git_init(manager)
    _git(["commit", "--allow-empty", "-m", "base"], manager)
    for clone in ("pod", "worker"):
        _git(["clone", "--no-hardlinks", str(manager), clone], tmp_path)
    pod = Pod(tmp_path, store)
    trees = WorktreeManager(tmp_path / "worker", tmp_path / "workspaces")
    manager_trees = WorktreeManager(manager, tmp_path / "reviews")
    request = make_request(manager_trees, test_command=("python", "-c", "print('tested')"))

    def start():
        runtime = KubernetesRuntime(
            kubernetes_config=KubernetesRuntimeConfig(context="test", namespace="test-ns"),
            client=pod,
        )
        return LocalExecutor(
            worktrees=trees,
            runner=Runner(),
            runtime=runtime,
            repo_id=request.repo_id,
            execution_store=store,
            shared_artifacts=artifacts,
        )

    return start, pod, manager_trees, request


@contextmanager
def worker_http(executor):
    app = create_app(executor, executor.worktrees)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", ws="none"))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                assert time.monotonic() < deadline
                time.sleep(0.01)
            url = f"http://127.0.0.1:{sock.getsockname()[1]}"
            with httpx.Client(base_url=url, trust_env=False) as client:
                yield client
        finally:
            server.should_exit = True
            thread.join(10)


def test_manager_reads_remote_commit_after_pod_loss(shared, system):
    store, artifacts = shared
    start, pod, manager, request = system
    with start() as executor, worker_http(executor) as http:
        remote = RemoteExecutor(
            base_url=str(http.base_url),
            client=http,
            worktrees=manager,
            repo_id=request.repo_id,
            worker_timeout_s=10,
            poll_interval_s=0.02,
        )
        handle = remote.submit(request)
        assert remote.submit(request) == handle
        result = remote.wait(handle)
        assert result.state == "succeeded", result.error
        assert result.stdout.strip() == "worker ok" and result.test_output == "tested"
        assert _git(["show", f"{result.commit_sha}:out"], manager.repo_root) == "done"
        eid = handle.execution_id
        assert pod.invocations == 1 and not pod.cp_from_calls
        assert pod.delete_states == [("succeeded", artifacts.pointer(eid), True)]
        assert not store.get(eid).cleanup_pending
        assert not list(store.artifact_root.iterdir())
        url = urlsplit(pod.config["upload"]["url"])
        assert parse_qs(url.query)["X-Amz-SignedHeaders"] == ["host;if-none-match"]
        assert url.path.endswith(f"/{eid}/staged")
        reader = S3Artifacts.configured(store.service_id)
        stored, bundle = reader.read(eid)
        assert stored == result and bundle
        assert artifacts.publish(result, bundle) == artifacts.pointer(eid)
        with pytest.raises(ArtifactError, match="conflicting"):
            artifacts.publish(replace(result, stdout="competing"), bundle)
        assert reader.read(eid) == (result, bundle)
        with pytest.raises(RuntimeError):
            store.complete(eid, result, artifacts.pointer(eid))
        digest = hashlib.sha256(result.stdout.encode()).hexdigest()
        artifacts.client.put_object(
            Bucket=artifacts.bucket,
            Key=f"{artifacts.prefix}/{eid}/{digest}/stdout.log",
            Body=b"corrupt",
        )
        assert http.get(f"/executions/{eid}/result").status_code == 503


@pytest.mark.parametrize("point", ["staged", "mark_finalizing", "publish", "complete"])
def test_restart_finishes_without_dispatch_or_premature_cleanup(
    shared, system, monkeypatch, point
):
    store, artifacts = shared
    start, pod, _, request = system

    def outage(*args):
        raise StorageUnavailable("injected outage")

    with start() as executor, monkeypatch.context() as patch:
        patch.setattr(store if point in ("mark_finalizing", "complete") else artifacts, point, outage)
        handle = executor.submit(request)
        with pytest.raises(ExecutionOutcomeUnknownError):
            executor.wait(handle)
        assert not pod.deleted_calls
        assert store.get(handle.execution_id).cleanup_pending
        assert store.get(handle.execution_id).artifact_path is None
    with start() as restarted:
        result = restarted.wait(handle)
        assert result.state == "succeeded", result.error
        assert restarted.durable_artifacts(handle)[1]
        assert pod.invocations == 1
        assert pod.delete_states == [
            ("succeeded", artifacts.pointer(handle.execution_id), True)
        ]


def test_killed_before_upload_does_not_invent_success(shared, system):
    store, artifacts = shared
    start, pod, _, request = system
    pod.kill = True
    with start() as executor:
        handle = executor.submit(request)
        result = executor.wait(handle)
        assert result.state == "failed" and result.commit_sha is None
        assert artifacts.read(handle.execution_id) == (result, None)
        assert pod.delete_states == [("failed", artifacts.pointer(handle.execution_id), True)]
    with pytest.raises(RuntimeError, match="backend mismatch"):
        store.bind_artifacts(None)


@pytest.mark.parametrize("fault", ["interrupted-delete", "duplicate-job"])
def test_retry_cleanup_only_after_durable_publication(shared, system, monkeypatch, fault):
    store, artifacts = shared
    start, pod, _, request = system

    def fail_delete(*args, **kwargs):
        raise KubernetesError("interrupted delete")

    publish = artifacts.publish

    def duplicate_after_upload(*args, **kwargs):
        path = publish(*args, **kwargs)
        duplicate = copy.deepcopy(pod.list("Job")[0])
        duplicate["metadata"].update(name="duplicate", uid="other-uid")
        pod.apply(duplicate)
        return path

    with start() as executor, monkeypatch.context() as patch:
        if fault == "duplicate-job":
            patch.setattr(artifacts, "publish", duplicate_after_upload)
        else:
            patch.setattr(pod, "delete", fail_delete)
        handle = executor.submit(request)
        assert executor.wait(handle).state == "succeeded"
        assert store.get(handle.execution_id).cleanup_pending
        assert store.get(handle.execution_id).artifact_path == artifacts.pointer(
            handle.execution_id
        )
        with pytest.raises(RuntimeError, match="cleanup"):
            executor.resolve_review(request.task_id, request.attempt)
    if fault == "duplicate-job":
        with start() as fenced:
            assert store.get(handle.execution_id).cleanup_pending
            with pytest.raises(RuntimeError, match="cleanup"):
                fenced.resolve_review(request.task_id, request.attempt, retry=True)
            assert pod.invocations == 1 and not pod.deleted_calls
        # Simulate an operator removing the duplicate outside CodeFury.
        del pod.objects[("Job", "duplicate")], pod.objects[("Pod", "duplicate-worker")]
    with start() as restarted:
        assert not store.get(handle.execution_id).cleanup_pending
        restarted.resolve_review(request.task_id, request.attempt)
        assert pod.invocations == 1 and len(pod.deleted_calls) == 1


def test_invalid_staging_is_not_trusted(shared, system, tmp_path):
    _, artifacts = shared
    start, _, _, request = system
    with start() as executor:
        handle = executor.submit(request)
        assert executor.wait(handle).state == "succeeded"
    eid = handle.execution_id
    data = artifacts.staged(eid)
    with pytest.raises(ArtifactError, match="checksum"):
        decode_staged(data[:-1], eid, request, tmp_path)
    with pytest.raises(ArtifactError, match="identity"):
        decode_staged(data, eid, replace(request, attempt=2), tmp_path)
    header, bundle = data[32:].split(b"\n", 1)
    bad = dict(json.loads(header), blocked_marker="false")
    body = json.dumps(bad).encode() + b"\n" + bundle
    with pytest.raises(ArtifactError, match="invalid staged result"):
        decode_staged(hashlib.sha256(body).digest() + body, eid, request, tmp_path)
