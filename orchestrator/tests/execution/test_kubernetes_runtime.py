"""Unit tests for the Kubernetes runtime over in-memory fakes (no cluster)."""

from __future__ import annotations

import base64
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from kubernetes_test_support import SUPERVISOR_ARGV, FakeClient
from orchestrator.config_models import ExecutionConfig, KubernetesRuntimeConfig
from orchestrator.execution.executor import ExecutionRequest
from orchestrator.execution.kubernetes_client import (
    KubernetesError,
    KubernetesTimeoutError,
)
from orchestrator.execution.kubernetes_cache import repo_cache_key as _repo_cache_key
from orchestrator.execution.kubernetes_manifests import job_name_for, safe_label_value
from orchestrator.execution.kubernetes_runtime import KubernetesRuntime
from orchestrator.execution.kubernetes_session import KubernetesSession as _KubernetesSession
from orchestrator.execution.process_runtime import ProcessRuntime
from orchestrator.execution.runner import RunnerResult
from orchestrator.execution.runtime_factory import build_runtime

_NAMESPACE = "test-ns"
_TRANSFER_SHA = "0123456789abcdef0123456789abcdef01234567"


def _git(args: list[str], cwd: Path) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, text=True, shell=False
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


class _Runner:
    def build_args(self, prompt: str) -> list[str]:
        return ["fake-worker", prompt]

    def run(self, prompt: str, cwd: Path) -> RunnerResult:
        del prompt, cwd
        raise AssertionError("KubernetesRuntime.run must not call Runner.run")


def _request(base_sha: str) -> ExecutionRequest:
    return ExecutionRequest(
        repo_id="repo-test",
        task_id="task-1",
        attempt=1,
        base_sha=base_sha,
        prompt="do the work",
        test_command=("/opt/venv/bin/python3", "-m", "pytest", "-q"),
        worker_timeout_s=60,
        test_timeout_s=30,
        commit_message="worker(task-1): do the work",
    )


def _make_runtime(*, supervisor_timeout: bool = False) -> tuple[KubernetesRuntime, FakeClient]:
    client = FakeClient()
    if supervisor_timeout:
        client.exec_errors[tuple(SUPERVISOR_ARGV)] = KubernetesTimeoutError(
            "supervisor timed out"
        )
    runtime = KubernetesRuntime(
        kubernetes_config=KubernetesRuntimeConfig(
            context="test-context", namespace=_NAMESPACE
        ),
        client=client,
    )
    return runtime, client


def _prepared(
    tmp_path: Path, git_init: Any, *, supervisor_timeout: bool = False
) -> tuple[KubernetesRuntime, FakeClient, _KubernetesSession, ExecutionRequest, list]:
    repo = tmp_path / "repo"
    git_init(repo)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(["add", "README.md"], cwd=repo)
    _git(["commit", "-m", "base"], cwd=repo)
    base_sha = _git(["rev-parse", "HEAD"], cwd=repo)
    runtime, client = _make_runtime(supervisor_timeout=supervisor_timeout)
    request = _request(base_sha)
    captured: list[tuple[str, str]] = []
    session = runtime.prepare(
        request,
        repo_root=repo,
        worktree=tmp_path / "unused-worktree",
        execution_id="exec-1",
        service_id="svc1",
        on_container_created=lambda uid, name: captured.append((uid, name)),
    )
    assert isinstance(session, _KubernetesSession)
    return runtime, client, session, request, captured


def test_release_staging_keeps_job_until_publication(tmp_path: Path, git_init: Any) -> None:
    runtime, client, session, _, _ = _prepared(tmp_path, git_init)
    assert session.artifact_dir.exists()
    runtime.release_staging(session)
    assert not session.artifact_dir.exists()
    assert not client.deleted_calls and not session.cleaned


def test_prepare_and_run_happy_path(tmp_path: Path, git_init: Any) -> None:
    runtime, client, session, request, captured = _prepared(tmp_path, git_init)

    assert captured == [(f"uid-{session.job_name}", f"{_NAMESPACE}/{session.job_name}")]
    assert captured[0][0] == session.job_uid
    assert [call[2] for call in client.cp_to_calls] == ["/tmp/base.bundle"]
    assert client.cp_to_calls[0][1].is_file()
    unpack_pod, unpack_argv, unpack_input, _timeout = client.exec_calls[-1]
    assert unpack_pod == session.pod_name
    assert unpack_argv[:2] == ["python", "-"]
    assert unpack_argv[2] == "/tmp/base.bundle" and unpack_argv[3] == request.base_sha
    assert unpack_argv[4] == "/workspace"
    assert unpack_input is not None and b"rev-parse" in unpack_input
    assert b"safe.directory" in unpack_input

    client.exec_calls.clear()
    result = runtime.run(session, request, runner=_Runner())

    config_pod, config_argv, config_input, _timeout = client.exec_calls[0]
    assert config_pod == session.pod_name
    assert config_argv[:2] == ["python", "-c"] and "codefury-request.json" in config_argv[2]
    assert config_input is not None
    assert json.loads(config_input.decode("utf-8")) == {
        "base_sha": request.base_sha,
        "worker_args": ["fake-worker", "do the work"],
        "test_command": ["python", "-m", "pytest", "-q"],
        "worker_timeout_s": 60,
        "test_timeout_s": 30,
    }
    assert client.exec_calls[1][1] == SUPERVISOR_ARGV
    assert client.exec_calls[1][3] == 60 + 30 + 120.0
    assert [call[1] for call in client.cp_from_calls] == [
        "/tmp/codefury-result.json",
        "/tmp/codefury-result.bundle",
    ]
    assert result.worker.returncode == 0 and result.tests.passed
    assert result.transfer_sha == _TRANSFER_SHA
    assert result.bundle_path is not None and result.bundle_path.is_file()
    assert result.blocked_marker is False


def test_run_timeout_synthesizes_timed_out_result_without_collecting(
    tmp_path: Path, git_init: Any
) -> None:
    runtime, client, session, request, _captured = _prepared(
        tmp_path, git_init, supervisor_timeout=True
    )
    result = runtime.run(session, request, runner=_Runner())

    assert (result.worker.returncode, result.worker.timed_out) == (-1, True)
    assert "deadline" in result.worker.stderr
    assert (result.tests.passed, result.tests.timed_out) == (False, True)
    assert result.bundle_path is None and result.transfer_sha is None
    assert ("Job", session.job_name, session.job_uid) in client.deleted_calls
    assert client.get("Job", session.job_name) is None and client.cp_from_calls == []
    runtime.cleanup(session)


def test_run_missing_result_raises(tmp_path: Path, git_init: Any) -> None:
    runtime, client, session, request, _captured = _prepared(tmp_path, git_init)
    client.omit_result = True
    with pytest.raises(KubernetesError, match="no such file"):
        runtime.run(session, request, runner=_Runner())


def test_run_missing_bundle_for_sha_raises(tmp_path: Path, git_init: Any) -> None:
    runtime, client, session, request, _captured = _prepared(tmp_path, git_init)
    client.omit_bundle = True
    with pytest.raises(KubernetesError, match="no such file"):
        runtime.run(session, request, runner=_Runner())


def test_run_invalid_transfer_sha_raises(tmp_path: Path, git_init: Any) -> None:
    runtime, client, session, request, _captured = _prepared(tmp_path, git_init)
    client.result_payload["transfer_sha"] = "not-a-sha"
    with pytest.raises(KubernetesError, match="invalid transfer SHA"):
        runtime.run(session, request, runner=_Runner())


def test_cleanup_deletes_job_with_uid_and_is_idempotent(tmp_path: Path, git_init: Any) -> None:
    runtime, client, session, _request_obj, _captured = _prepared(tmp_path, git_init)
    runtime.cleanup(session)
    assert ("Job", session.job_name, session.job_uid) in client.deleted_calls
    assert client.get("Job", session.job_name) is None
    assert session.cleaned is True and not session.artifact_dir.exists()
    calls_before = list(client.deleted_calls)
    runtime.cleanup(session)
    assert client.deleted_calls == calls_before


def test_cleanup_delete_failure_raises(tmp_path: Path, git_init: Any) -> None:
    runtime, client, session, _request_obj, _captured = _prepared(tmp_path, git_init)
    client.delete_failures.add(("Job", session.job_name))
    with pytest.raises(KubernetesError, match="cleanup incomplete"):
        runtime.cleanup(session)
    assert session.cleaned is False
    client.delete_failures.clear()
    runtime.cleanup(session)


@dataclass
class _Record:
    execution_id: str
    runtime_kind: str = "kubernetes"
    state: str = "running"
    container_id: str | None = None
    container_name: str | None = None
    cleanup_pending: bool = False


def _seed_owned(client: FakeClient, *, execution_id: str, uid: str, service_id: str = "svc1") -> str:
    job_name = job_name_for(service_id, execution_id)
    labels = {
        "io.codefury.managed": "true",
        "io.codefury.runtime": "kubernetes",
        "io.codefury.service_id": safe_label_value(service_id),
        "io.codefury.execution_id": safe_label_value(execution_id),
    }
    client.apply(
        {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {"name": job_name, "namespace": _NAMESPACE, "uid": uid, "labels": labels},
            "spec": {},
        }
    )
    return job_name


def test_reconcile_matching_kubernetes_record_is_cleaned() -> None:
    runtime, client = _make_runtime()
    job_name = _seed_owned(client, execution_id="exec-1", uid="job-uid-1")
    record = _Record(
        execution_id="exec-1", container_id="job-uid-1", container_name=f"{_NAMESPACE}/{job_name}"
    )
    result = runtime.reconcile([record], service_id="svc1")
    assert result.cleaned_execution_ids == frozenset({"exec-1"}) and result.cleanup_errors == {}
    assert client.get("Job", job_name) is None
    assert client.list("Pod", selector=f"job-name={job_name}") == []


def test_reconcile_job_absent_record_is_cleaned() -> None:
    runtime, client = _make_runtime()
    job_name = job_name_for("svc1", "exec-1")
    record = _Record(
        execution_id="exec-1", container_id="job-uid-1", container_name=f"{_NAMESPACE}/{job_name}"
    )
    result = runtime.reconcile([record], service_id="svc1")
    assert result.cleaned_execution_ids == frozenset({"exec-1"})
    assert result.cleanup_errors == {}


def test_reconcile_uid_mismatch_errors_and_keeps_job() -> None:
    runtime, client = _make_runtime()
    job_name = _seed_owned(client, execution_id="exec-1", uid="actual-uid")
    record = _Record(execution_id="exec-1", container_id="other-uid", container_name=job_name)
    result = runtime.reconcile([record], service_id="svc1")
    assert result.cleaned_execution_ids == frozenset() and set(result.cleanup_errors) == {"exec-1"}
    assert "does not match" in result.cleanup_errors["exec-1"]
    assert client.get("Job", job_name) is not None


def test_reconcile_non_kubernetes_running_record_errors() -> None:
    runtime, _client = _make_runtime()
    record = _Record(execution_id="exec-9", runtime_kind="process", state="running")
    result = runtime.reconcile([record], service_id="svc1")
    assert result.cleaned_execution_ids == frozenset()
    assert result.cleanup_errors == {
        "exec-9": "non-Kubernetes cleanup cannot be confirmed by Kubernetes runtime"
    }


def test_reconcile_orphan_owned_job_is_swept() -> None:
    runtime, client = _make_runtime()
    job_name = _seed_owned(client, execution_id="orphan-exec", uid="orphan-uid")
    result = runtime.reconcile([], service_id="svc1")
    assert result.cleaned_execution_ids == frozenset() and result.cleanup_errors == {}
    assert client.get("Job", job_name) is None
    assert client.list("Pod", selector=f"job-name={job_name}") == []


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
    runtime, client = _make_runtime()
    _seed_pod(client, "job-1", "job-1-a", "Pending")
    _seed_pod(client, "job-1", "job-1-b", "Running")
    assert runtime._recovery.wait_for_worker_pod("job-1", timeout_s=5) == "job-1-b"
    _seed_pod(client, "job-2", "job-2-a", "Failed")
    with pytest.raises(KubernetesError, match="failed"):
        runtime._recovery.wait_for_worker_pod("job-2", timeout_s=5)


def test_wait_for_worker_pod_timeout() -> None:
    runtime, _client = _make_runtime()
    with pytest.raises(KubernetesTimeoutError):
        runtime._recovery.wait_for_worker_pod("job-missing", timeout_s=0.2)


def test_fresh_worker_pod_requires_exactly_one_running() -> None:
    runtime, client = _make_runtime()
    with pytest.raises(KubernetesError, match="exactly one"):
        runtime._recovery.fresh_worker_pod("job-1")
    _seed_pod(client, "job-1", "job-1-a", "Running")
    _seed_pod(client, "job-1", "job-1-b", "Running")
    with pytest.raises(KubernetesError, match="exactly one"):
        runtime._recovery.fresh_worker_pod("job-1")
    del client.objects[("Pod", "job-1-b")]
    assert runtime._recovery.fresh_worker_pod("job-1") == "job-1-a"


@pytest.mark.parametrize(
    "overrides,field",
    [({"context": None}, "context"), ({"namespace": None}, "namespace")],
)
def test_runtime_requires_context_and_namespace(
    overrides: dict[str, Any], field: str
) -> None:
    values: dict[str, Any] = {"context": "ctx", "namespace": _NAMESPACE}
    values.update(overrides)
    with pytest.raises(ValueError, match=field):
        KubernetesRuntime(
            kubernetes_config=KubernetesRuntimeConfig(**values), client=FakeClient()
        )


def test_build_runtime_kubernetes_and_process() -> None:
    kubernetes_execution = ExecutionConfig(
        runtime="kubernetes",
        kubernetes=KubernetesRuntimeConfig(context="ctx", namespace=_NAMESPACE),
    )
    built_kubernetes = build_runtime(kubernetes_execution, runner=_Runner())
    built_process = build_runtime(ExecutionConfig(runtime="process"), runner=_Runner())
    assert isinstance(built_kubernetes, KubernetesRuntime) and built_kubernetes.kind == "kubernetes"
    assert isinstance(built_process, ProcessRuntime)


def _owned_pod(pod_name: str, execution_id: str, uid: str = "pod-uid-1") -> dict:
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": pod_name,
            "namespace": _NAMESPACE,
            "uid": uid,
            "ownerReferences": [{
                "kind": "Job", "name": job_name_for("svc1", execution_id),
                "uid": "job-uid-1", "controller": True,
            }],
            "labels": {
                "io.codefury.managed": "true",
                "io.codefury.runtime": "kubernetes",
                "io.codefury.service_id": safe_label_value("svc1"),
                "io.codefury.execution_id": safe_label_value(execution_id),
                "job-name": job_name_for("svc1", execution_id),
            },
        },
        "status": {"phase": "Running"},
    }


def test_reconcile_missing_job_deletes_owned_pods_and_confirms_gone() -> None:
    runtime, client = _make_runtime()
    job_name = job_name_for("svc1", "exec-1")
    pod = _owned_pod(f"{job_name}-abcde", "exec-1")
    client.objects[("Pod", pod["metadata"]["name"])] = pod
    record = _Record(
        execution_id="exec-1", container_id="job-uid-1",
        container_name=f"{_NAMESPACE}/{job_name}",
    )
    result = runtime.reconcile([record], service_id="svc1")
    assert result.cleaned_execution_ids == frozenset({"exec-1"})
    assert result.cleanup_errors == {}
    assert client.get("Pod", pod["metadata"]["name"]) is None
    assert ("Pod", pod["metadata"]["name"], "pod-uid-1") in client.deleted_calls


def test_reconcile_missing_job_foreign_pod_is_kept_and_errors() -> None:
    runtime, client = _make_runtime()
    job_name = job_name_for("svc1", "exec-1")
    pod = _owned_pod(f"{job_name}-abcde", "someone-else")
    pod["metadata"]["labels"]["job-name"] = job_name
    client.objects[("Pod", pod["metadata"]["name"])] = pod
    record = _Record(
        execution_id="exec-1", container_id="job-uid-1",
        container_name=f"{_NAMESPACE}/{job_name}",
    )
    result = runtime.reconcile([record], service_id="svc1")
    assert result.cleaned_execution_ids == frozenset()
    assert set(result.cleanup_errors) == {"exec-1"}
    assert client.get("Pod", pod["metadata"]["name"]) is not None


def test_reconcile_job_without_uid_is_not_deleted() -> None:
    runtime, client = _make_runtime()
    job_name = job_name_for("svc1", "exec-1")
    client.objects[("Job", job_name)] = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": job_name,
            "namespace": _NAMESPACE,
            "labels": {
                "io.codefury.managed": "true",
                "io.codefury.runtime": "kubernetes",
                "io.codefury.service_id": safe_label_value("svc1"),
                "io.codefury.execution_id": safe_label_value("exec-1"),
            },
        },
        "spec": {},
    }
    record = _Record(
        execution_id="exec-1", container_id="job-uid-1",
        container_name=f"{_NAMESPACE}/{job_name}",
    )
    result = runtime.reconcile([record], service_id="svc1")
    assert result.cleaned_execution_ids == frozenset()
    assert set(result.cleanup_errors) == {"exec-1"}
    assert client.get("Job", job_name) is not None


def test_run_refuses_replaced_pod(tmp_path: Path, git_init: Any) -> None:
    runtime, client, session, request, _captured = _prepared(tmp_path, git_init)
    original_uid = session.pod_uid
    assert original_uid
    replaced = _owned_pod(session.pod_name, "exec-1", uid="replacement-uid")
    client.objects[("Pod", session.pod_name)] = replaced
    client.exec_calls.clear()
    with pytest.raises(KubernetesError, match="identity changed"):
        runtime.run(session, request, runner=_Runner())
    assert client.exec_calls == []


def test_collect_refuses_pod_swapped_during_supervisor(
    tmp_path: Path, git_init: Any
) -> None:
    runtime, client, session, request, _captured = _prepared(tmp_path, git_init)
    real_exec = client.exec

    def swapping_exec(pod, argv, **kwargs):
        result = real_exec(pod, argv, **kwargs)
        if list(argv) == SUPERVISOR_ARGV:
            swapped = _owned_pod(session.pod_name, "exec-1", uid="replacement-uid")
            client.objects[("Pod", session.pod_name)] = swapped
        return result

    client.exec = swapping_exec  # type: ignore[method-assign]
    with pytest.raises(KubernetesError, match="identity changed"):
        runtime.run(session, request, runner=_Runner())
    assert client.cp_from_calls == []


def _seed_cache(client: FakeClient, *, token: str = "test-token", with_secret: bool = True) -> None:
    if with_secret:
        client.objects[("Secret", "codefury-cache-token")] = {
            "metadata": {"name": "codefury-cache-token", "namespace": _NAMESPACE},
            "data": {"token": base64.b64encode(token.encode()).decode()},
        }
    client.objects[("Pod", "codefury-git-cache-x")] = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": "codefury-git-cache-x",
            "namespace": _NAMESPACE,
            "uid": "cache-uid",
            "labels": {"app": "codefury-git-cache"},
        },
        "spec": {"nodeName": "node-1"},
        "status": {"phase": "Running", "podIP": "10.0.0.9"},
    }


def _prepare_with_cache(
    tmp_path: Path, git_init: Any, *, seed: bool = True, cache_enabled: bool = True,
    with_secret: bool = True,
):
    repo = tmp_path / "repo"
    git_init(repo)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(["add", "README.md"], cwd=repo)
    _git(["commit", "-m", "base"], cwd=repo)
    base_sha = _git(["rev-parse", "HEAD"], cwd=repo)
    client = FakeClient()
    if seed:
        _seed_cache(client, with_secret=with_secret)
    runtime = KubernetesRuntime(
        kubernetes_config=KubernetesRuntimeConfig(
            context="test-context", namespace=_NAMESPACE, cache_enabled=cache_enabled
        ),
        client=client,
    )
    request = _request(base_sha)
    session = runtime.prepare(
        request,
        repo_root=repo,
        worktree=tmp_path / "unused",
        execution_id="exec-1",
        service_id="svc1",
    )
    assert isinstance(session, _KubernetesSession)
    return runtime, client, session, request


def _fetch_argv(request: ExecutionRequest) -> tuple[str, ...]:

    return (
        "python", "-",
        "http://10.0.0.9:8080",
        "/tmp/.cache-token",
        _repo_cache_key(request.repo_id),
        request.base_sha,
        "/tmp/base.bundle",
        "/workspace",
    )


def test_prepare_cache_hit_skips_bundle_copy(tmp_path: Path, git_init: Any) -> None:
    _runtime, client, session, request = _prepare_with_cache(tmp_path, git_init)
    fetch_calls = [c for c in client.exec_calls if c[1][2:3] and str(c[1][2]).startswith("http://10.0.0.9")]
    assert len(fetch_calls) == 1
    assert _fetch_argv(request)[:3] == tuple(fetch_calls[0][1][:3])
    assert [c[2] for c in client.cp_to_calls] == ["/tmp/.cache-token"]


def test_prepare_cache_miss_falls_back_and_populates(tmp_path: Path, git_init: Any) -> None:
    runtime, client, session, request = _prepare_with_cache(tmp_path, git_init)
    del runtime, session
    repo = tmp_path / "repo"
    base_sha = _git(["rev-parse", "HEAD"], cwd=repo)
    client2 = FakeClient()
    _seed_cache(client2)
    runtime2 = KubernetesRuntime(
        kubernetes_config=KubernetesRuntimeConfig(
            context="test-context", namespace=_NAMESPACE
        ),
        client=client2,
    )
    request2 = _request(base_sha)
    client2.exec_overrides[_fetch_argv(request2)] = subprocess.CompletedProcess(
        list(_fetch_argv(request2)), 2, b"", b""
    )
    session2 = runtime2.prepare(
        request2,
        repo_root=repo,
        worktree=tmp_path / "unused",
        execution_id="exec-1",
        service_id="svc1",
    )
    assert isinstance(session2, _KubernetesSession)
    assert any(remote == "/tmp/base.bundle" for _pod, _local, remote in client2.cp_to_calls)
    [(_, argv, data, _)] = [call for call in client2.exec_calls if "publish" in call[1]]
    assert data and len(data) == int(argv[3])
    assert not any(remote.startswith("/cache/") for _, _, remote in client2.cp_to_calls)


def test_prepare_populate_failure_is_swallowed(tmp_path: Path, git_init: Any) -> None:
    repo = tmp_path / "repo"
    git_init(repo)
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(["add", "README.md"], cwd=repo)
    _git(["commit", "-m", "base"], cwd=repo)
    base_sha = _git(["rev-parse", "HEAD"], cwd=repo)
    client = FakeClient()
    _seed_cache(client)
    runtime = KubernetesRuntime(
        kubernetes_config=KubernetesRuntimeConfig(
            context="test-context", namespace=_NAMESPACE
        ),
        client=client,
    )
    request = _request(base_sha)
    client.exec_overrides[_fetch_argv(request)] = subprocess.CompletedProcess(
        list(_fetch_argv(request)), 2, b"", b""
    )
    real_exec = client.exec

    def failing_publish(pod, argv, **kwargs):
        result = real_exec(pod, argv, **kwargs)
        if "publish" in argv:
            return subprocess.CompletedProcess(list(argv), 1, b"", b"boom")
        return result

    client.exec = failing_publish  # type: ignore[method-assign]
    session = runtime.prepare(
        request,
        repo_root=repo,
        worktree=tmp_path / "unused",
        execution_id="exec-1",
        service_id="svc1",
    )
    assert isinstance(session, _KubernetesSession)


def test_prepare_cache_disabled_uses_direct_transfer(tmp_path: Path, git_init: Any) -> None:
    _runtime, client, _session, _request_obj = _prepare_with_cache(
        tmp_path, git_init, cache_enabled=False
    )
    assert any(remote == "/tmp/base.bundle" for _p, _l, remote in client.cp_to_calls)
    assert not any(
        str(argv[2]).startswith("http://") for _p, argv, _i, _t in client.exec_calls if len(argv) > 2
    )


def test_prepare_missing_secret_falls_back(tmp_path: Path, git_init: Any) -> None:
    _runtime, client, _session, _request_obj = _prepare_with_cache(
        tmp_path, git_init, with_secret=False
    )
    assert any(remote == "/tmp/base.bundle" for _p, _l, remote in client.cp_to_calls)
