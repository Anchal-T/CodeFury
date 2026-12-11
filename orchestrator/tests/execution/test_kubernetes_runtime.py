"""Unit tests for the Kubernetes runtime over in-memory fakes (no cluster)."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest
from test_kubernetes_workspace import FakeClient
from orchestrator.config_models import ExecutionConfig, KubernetesRuntimeConfig
from orchestrator.execution.executor import ExecutionRequest
from orchestrator.execution.kubernetes_client import KubernetesError, KubernetesTimeoutError
from orchestrator.execution.kubernetes_job import (
    KubernetesJobManager,
    job_name_for,
    pvc_name_for,
    safe_label_value,
)
from orchestrator.execution.kubernetes_runtime import KubernetesRuntime, _KubernetesSession
from orchestrator.execution.kubernetes_workspace import KubernetesWorkspaceManager
from orchestrator.execution.process_runtime import ProcessRuntime
from orchestrator.execution.runner import RunnerResult
from orchestrator.execution.runtime_factory import build_runtime

_NAMESPACE = "test-ns"
_TRANSFER_SHA = "0123456789abcdef0123456789abcdef01234567"
_SUPERVISOR_ARGV = ["python", "/opt/codefury/worker_runtime.py", "/tmp/codefury-request.json"]


def _write_collected(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "worker": {
            "returncode": 0, "stdout": "worker ok", "stderr": "", "timed_out": False, "duration_s": 0.25
        },
        "tests": {"passed": True, "output": "1 passed", "timed_out": False, "returncode": 0},
        "transfer_sha": _TRANSFER_SHA,
        "blocked_marker": False,
    }
    (dest_dir / "codefury-result.json").write_text(json.dumps(payload), encoding="utf-8")
    (dest_dir / "codefury-result.bundle").write_bytes(b"fake-transfer-bundle")
    return dest_dir


class StubWorkspace:
    """Seeds an owned PVC in the fake client; writes valid artifacts on collect."""

    def __init__(self, client: FakeClient, *, pvc_uid: str = "pvc-uid") -> None:
        self._client, self._pvc_uid = client, pvc_uid
        self.stage_calls: list[dict[str, Any]] = []
        self.collect_calls: list[dict[str, Any]] = []

    def stage(
        self, *, job_name: str, pvc_name: str, labels: Mapping[str, str],
        annotations: Mapping[str, str], bundle_path: Path, base_sha: str,
    ) -> dict[str, Any]:
        call = {
            "job_name": job_name, "pvc_name": pvc_name, "labels": dict(labels),
            "annotations": dict(annotations), "bundle_path": bundle_path, "base_sha": base_sha,
        }
        self.stage_calls.append(call)
        self._client.apply({
            "apiVersion": "v1", "kind": "PersistentVolumeClaim",
            "metadata": {"name": pvc_name, "namespace": _NAMESPACE, "uid": self._pvc_uid, "labels": dict(labels)},
            "spec": {
                "accessModes": ["ReadWriteOnce"], "storageClassName": "standard",
                "resources": {"requests": {"storage": "1Gi"}},
            },
        })
        return {"metadata": {"name": pvc_name, "uid": self._pvc_uid}}

    def collect(self, *, job_name: str, pvc_name: str, labels: Mapping[str, str], dest_dir: Path) -> Path:
        call = {"job_name": job_name, "pvc_name": pvc_name, "labels": dict(labels), "dest_dir": dest_dir}
        self.collect_calls.append(call)
        return _write_collected(dest_dir)


class _Runner:
    def build_args(self, prompt: str) -> list[str]:
        return ["fake-worker", prompt]

    def run(self, prompt: str, cwd: Path) -> RunnerResult:
        del prompt, cwd
        raise AssertionError("KubernetesRuntime.run must not call Runner.run")


@dataclass(frozen=True)
class _Record:
    execution_id: str
    runtime_kind: str = "kubernetes"
    state: str = "running"
    container_id: str | None = None
    container_name: str | None = None
    cleanup_pending: bool = False


def _make_runtime(*, supervisor_timeout: bool = False) -> tuple[KubernetesRuntime, FakeClient, StubWorkspace]:
    client = FakeClient()
    if supervisor_timeout:
        client.exec_errors[tuple(_SUPERVISOR_ARGV)] = KubernetesTimeoutError("supervisor timed out")
    workspace = StubWorkspace(client)
    config = KubernetesRuntimeConfig(
        context="ctx", namespace=_NAMESPACE, storage_class="standard",
        image="codefury-worker:test", poll_interval_s=0.01,
    )
    runtime = KubernetesRuntime(
        kubernetes_config=config, client=client, job_manager=KubernetesJobManager(client),
        workspace=cast(KubernetesWorkspaceManager, workspace),
    )
    return runtime, client, workspace


def _run_git(args: list[str], *, cwd: Path) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, text=True, shell=False, check=True
    )
    return proc.stdout.strip()


def _make_repo(tmp_path: Path, git_init: Any) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    git_init(repo)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _run_git(["add", "README.md"], cwd=repo)
    _run_git(["commit", "-m", "base"], cwd=repo)
    return repo, _run_git(["rev-parse", "HEAD"], cwd=repo)


def _request(base_sha: str) -> ExecutionRequest:
    return ExecutionRequest(
        repo_id="repo-1", task_id="task-1", attempt=1, base_sha=base_sha, prompt="do the work",
        test_command=("/opt/venv/bin/python3", "-m", "pytest", "-q"),
        worker_timeout_s=10.0, test_timeout_s=5.0, commit_message="worker(task-1): do the work",
    )


def _prepared(tmp_path: Path, git_init: Any, *, supervisor_timeout: bool = False):
    repo, base_sha = _make_repo(tmp_path, git_init)
    runtime, client, workspace = _make_runtime(supervisor_timeout=supervisor_timeout)
    request = _request(base_sha)
    captured: list[tuple[str, str]] = []
    session = runtime.prepare(
        request, repo_root=repo, worktree=tmp_path / "unused", execution_id="exec-1", service_id="svc1",
        on_container_created=lambda uid, name: captured.append((uid, name)),
    )
    assert isinstance(session, _KubernetesSession)
    return runtime, client, workspace, session, request, captured


def _seed_owned(client: FakeClient, *, execution_id: str, uid: str, service_id: str = "svc1") -> tuple[str, str]:
    job_name = job_name_for(service_id, execution_id)
    pvc_name = pvc_name_for(job_name)
    labels = {
        "io.codefury.managed": "true", "io.codefury.service_id": safe_label_value(service_id),
        "io.codefury.execution_id": safe_label_value(execution_id),
    }
    job_meta = {"name": job_name, "namespace": _NAMESPACE, "uid": uid, "labels": labels}
    pvc_meta = {"name": pvc_name, "namespace": _NAMESPACE, "uid": f"uid-{pvc_name}", "labels": labels}
    client.apply({"apiVersion": "batch/v1", "kind": "Job", "metadata": job_meta, "spec": {}})
    client.apply({"apiVersion": "v1", "kind": "PersistentVolumeClaim", "metadata": pvc_meta, "spec": {}})
    return job_name, pvc_name


def test_prepare_and_run_happy_path(tmp_path: Path, git_init: Any) -> None:
    runtime, client, workspace, session, request, captured = _prepared(tmp_path, git_init)

    assert captured == [(f"uid-{session.job_name}", f"{_NAMESPACE}/{session.job_name}")]
    assert captured[0][0] == session.job_uid
    assert workspace.stage_calls[0]["base_sha"] == request.base_sha
    assert workspace.stage_calls[0]["bundle_path"].is_file()
    pods = client.list("Pod", selector=f"job-name={session.job_name}")
    assert [pod["metadata"]["name"] for pod in pods] == [session.pod_name]
    result = runtime.run(session, request, runner=_Runner())

    config_pod, config_argv, config_input, _timeout = client.exec_calls[0]
    assert config_pod == session.pod_name
    assert config_argv[:2] == ["python", "-c"] and "codefury-request.json" in config_argv[2]
    assert config_input is not None
    assert json.loads(config_input.decode("utf-8")) == {
        "base_sha": request.base_sha, "worker_args": ["fake-worker", "do the work"],
        "test_command": ["python", "-m", "pytest", "-q"], "worker_timeout_s": 10.0, "test_timeout_s": 5.0,
    }
    assert (client.exec_calls[1][1], client.exec_calls[1][3]) == (_SUPERVISOR_ARGV, 135.0)
    assert (result.worker.returncode, result.worker.stdout, result.worker.timed_out) == (0, "worker ok", False)
    assert (result.tests.passed, result.tests.output, result.transfer_sha) == (True, "1 passed", _TRANSFER_SHA)
    assert result.bundle_path is not None and result.bundle_path.name == "codefury-result.bundle"
    assert result.bundle_path.is_file() and result.blocked_marker is False
    runtime.cleanup(session)


def test_run_supervisor_timeout_synthesizes_result_and_terminates(tmp_path: Path, git_init: Any) -> None:
    runtime, client, workspace, session, request, _captured = _prepared(
        tmp_path, git_init, supervisor_timeout=True
    )
    result = runtime.run(session, request, runner=_Runner())

    assert (result.worker.returncode, result.worker.timed_out) == (-1, True)
    assert "deadline" in result.worker.stderr
    assert (result.tests.passed, result.tests.timed_out) == (False, True)
    assert result.bundle_path is None and result.transfer_sha is None
    assert ("Job", session.job_name, session.job_uid) in client.deleted_calls
    assert client.get("Job", session.job_name) is None and workspace.collect_calls == []
    runtime.cleanup(session)


def test_cleanup_deletes_job_and_pvc_with_uids_and_is_idempotent(tmp_path: Path, git_init: Any) -> None:
    runtime, client, _workspace, session, _request, _captured = _prepared(tmp_path, git_init)
    runtime.cleanup(session)
    assert ("Job", session.job_name, session.job_uid) in client.deleted_calls
    assert ("PersistentVolumeClaim", session.pvc_name, "pvc-uid") in client.deleted_calls
    assert (client.get("Job", session.job_name), client.get("PersistentVolumeClaim", session.pvc_name)) == (None, None)
    assert session.cleaned is True and not session.artifact_dir.exists()
    calls_before = list(client.deleted_calls)
    runtime.cleanup(session)
    assert client.deleted_calls == calls_before


def test_cleanup_delete_failure_raises(tmp_path: Path, git_init: Any) -> None:
    runtime, client, _workspace, session, _request, _captured = _prepared(tmp_path, git_init)
    client.delete_failures.add(("Job", session.job_name))
    with pytest.raises(KubernetesError, match="cleanup incomplete"):
        runtime.cleanup(session)

    assert session.cleaned is False
    assert client.get("PersistentVolumeClaim", session.pvc_name) is None
    client.delete_failures.clear()
    runtime.cleanup(session)


def test_reconcile_matching_kubernetes_record_is_cleaned() -> None:
    runtime, client, _workspace = _make_runtime()
    job_name, pvc_name = _seed_owned(client, execution_id="exec-1", uid="job-uid-1")
    record = _Record(
        execution_id="exec-1", container_id="job-uid-1", container_name=f"{_NAMESPACE}/{job_name}"
    )
    result = runtime.reconcile([record], service_id="svc1")

    assert result.cleaned_execution_ids == frozenset({"exec-1"}) and result.cleanup_errors == {}
    gone = (client.get("Job", job_name), client.get("PersistentVolumeClaim", pvc_name))
    assert gone == (None, None) and client.list("Pod", selector=f"job-name={job_name}") == []


def test_reconcile_uid_mismatch_errors_and_keeps_job() -> None:
    runtime, client, _workspace = _make_runtime()
    job_name, _pvc_name = _seed_owned(client, execution_id="exec-1", uid="actual-uid")
    record = _Record(execution_id="exec-1", container_id="other-uid", container_name=job_name)
    result = runtime.reconcile([record], service_id="svc1")

    assert result.cleaned_execution_ids == frozenset() and set(result.cleanup_errors) == {"exec-1"}
    assert "does not match" in result.cleanup_errors["exec-1"]
    assert client.get("Job", job_name) is not None


def test_reconcile_non_kubernetes_running_record_errors() -> None:
    runtime, _client, _workspace = _make_runtime()
    record = _Record(execution_id="exec-9", runtime_kind="process", state="running")
    result = runtime.reconcile([record], service_id="svc1")

    assert result.cleaned_execution_ids == frozenset()
    assert result.cleanup_errors == {
        "exec-9": "non-Kubernetes cleanup cannot be confirmed by Kubernetes runtime"
    }


def test_reconcile_orphan_owned_job_is_swept() -> None:
    runtime, client, _workspace = _make_runtime()
    job_name, pvc_name = _seed_owned(client, execution_id="orphan-exec", uid="orphan-uid")
    result = runtime.reconcile([], service_id="svc1")

    assert result.cleaned_execution_ids == frozenset() and result.cleanup_errors == {}
    gone = (client.get("Job", job_name), client.get("PersistentVolumeClaim", pvc_name))
    assert gone == (None, None) and client.list("Pod", selector=f"job-name={job_name}") == []


@pytest.mark.parametrize(
    "overrides,field",
    [({"context": None}, "context"), ({"namespace": None}, "namespace"), ({"storage_class": None}, "storage_class")],
)
def test_runtime_requires_context_namespace_and_storage_class(overrides: dict[str, Any], field: str) -> None:
    values: dict[str, Any] = {"context": "ctx", "namespace": _NAMESPACE, "storage_class": "standard"}
    values.update(overrides)
    with pytest.raises(ValueError, match=field):
        KubernetesRuntime(kubernetes_config=KubernetesRuntimeConfig(**values), client=FakeClient())


def test_build_runtime_kubernetes_and_process() -> None:
    kubernetes_execution = ExecutionConfig(
        runtime="kubernetes",
        kubernetes=KubernetesRuntimeConfig(context="ctx", namespace=_NAMESPACE, storage_class="standard"),
    )
    built_kubernetes = build_runtime(kubernetes_execution, runner=_Runner())
    built_process = build_runtime(ExecutionConfig(runtime="process"), runner=_Runner())
    assert isinstance(built_kubernetes, KubernetesRuntime) and built_kubernetes.kind == "kubernetes"
    assert isinstance(built_process, ProcessRuntime)


def test_reconcile_pvc_without_job_is_cleaned() -> None:
    """Crash after PVC staging but before Job creation: PVC-only cleanup."""
    runtime, client, _workspace = _make_runtime()
    job_name, pvc_name = _seed_owned(client, execution_id="exec-1", uid="job-uid-1")
    del client.objects[("Job", job_name)]
    record = _Record(
        execution_id="exec-1", container_id=None, container_name=f"{_NAMESPACE}/{job_name}"
    )
    result = runtime.reconcile([record], service_id="svc1")
    assert result.cleaned_execution_ids == frozenset({"exec-1"})
    assert result.cleanup_errors == {}
    assert client.get("PersistentVolumeClaim", pvc_name) is None


def _seed_pod(client: FakeClient, job_name: str, pod_name: str, phase: str) -> None:
    client.objects[("Pod", pod_name)] = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": pod_name,
            "namespace": _NAMESPACE,
            "uid": f"uid-{pod_name}",
            "labels": {"job-name": job_name},
        },
        "status": {"phase": phase},
    }


def test_wait_for_worker_pod_returns_running_and_fails_fast_on_failed() -> None:
    runtime, client, _workspace = _make_runtime()
    _seed_pod(client, "job-1", "job-1-a", "Pending")
    _seed_pod(client, "job-1", "job-1-b", "Running")
    assert runtime._recovery.wait_for_worker_pod("job-1", timeout_s=5) == "job-1-b"
    _seed_pod(client, "job-2", "job-2-a", "Failed")
    with pytest.raises(KubernetesError, match="failed"):
        runtime._recovery.wait_for_worker_pod("job-2", timeout_s=5)


def test_wait_for_worker_pod_timeout() -> None:
    runtime, _client, _workspace = _make_runtime()
    with pytest.raises(KubernetesTimeoutError):
        runtime._recovery.wait_for_worker_pod("job-missing", timeout_s=0.2)


def test_fresh_worker_pod_requires_exactly_one_running() -> None:
    runtime, client, _workspace = _make_runtime()
    with pytest.raises(KubernetesError, match="exactly one"):
        runtime._recovery.fresh_worker_pod("job-1")
    _seed_pod(client, "job-1", "job-1-a", "Running")
    _seed_pod(client, "job-1", "job-1-b", "Running")
    with pytest.raises(KubernetesError, match="exactly one"):
        runtime._recovery.fresh_worker_pod("job-1")
    del client.objects[("Pod", "job-1-b")]
    assert runtime._recovery.fresh_worker_pod("job-1") == "job-1-a"
