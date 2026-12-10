"""Unit tests for staging/collecting Kubernetes workspace PVCs (no cluster)."""

from __future__ import annotations

import copy
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from orchestrator.execution.kubernetes_client import (
    KubectlClient,
    KubernetesError,
    OwnershipConflictError,
)
from orchestrator.execution.kubernetes_workspace import (
    KubernetesWorkspaceManager,
    WorkspaceConfig,
    build_helper_pod_manifest,
)

_BASE_SHA = "0123456789abcdef0123456789abcdef01234567"
_BUNDLE_REF = "refs/orchestrator/incoming/base-source-x"
_BUNDLE_REMOTE = "/codefury-data/input/base.bundle"
_REPO_DIR = "/codefury-data/repo"


def _normalize(kind: str) -> str:
    return "PersistentVolumeClaim" if kind.lower() == "persistentvolumeclaim" else kind.capitalize()


class FakeClient(KubectlClient):
    """In-memory kubectl client; Job apply/delete cascade to its worker Pod."""

    def __init__(
        self, *, storage_classes: set[str] | None = None, head_sha: str = _BASE_SHA, base_sha: str = _BASE_SHA
    ) -> None:
        super().__init__(context="test-context", namespace="test-ns")
        self.storage_classes = {"standard"} if storage_classes is None else set(storage_classes)
        self.head_sha, self.base_sha = head_sha, base_sha
        self.objects: dict[tuple[str, str], dict[str, Any]] = {}
        self.applied: list[dict[str, Any]] = []
        self.deleted: list[tuple[str, str]] = []
        self.deleted_calls: list[tuple[str, str, str | None]] = []
        self.events: list[tuple[Any, ...]] = []
        self.exec_calls: list[tuple[str, list[str], bytes | None, float | None]] = []
        self.cp_to_calls: list[tuple[str, Path, str]] = []
        self.cp_from_calls: list[tuple[str, str, Path]] = []
        self.exec_overrides: dict[tuple[str, ...], subprocess.CompletedProcess[bytes]] = {}
        self.exec_errors: dict[tuple[str, ...], Exception] = {}
        self.delete_failures: set[tuple[str, str]] = set()

    def get(self, kind: str, name: str) -> dict[str, Any] | None:
        normalized = _normalize(kind)
        if normalized == "Storageclass":
            return {"metadata": {"name": name}} if name in self.storage_classes else None
        stored = self.objects.get((normalized, name))
        return copy.deepcopy(stored) if stored is not None else None

    def list(self, kind: str, *, selector: str | None = None) -> list[dict[str, Any]]:
        pairs = dict(part.split("=", 1) for part in selector.split(",") if "=" in part) if selector else {}
        normalized = _normalize(kind)
        return [
            copy.deepcopy(obj)
            for (stored_kind, _name), obj in self.objects.items()
            if stored_kind == normalized
            and all(((obj.get("metadata") or {}).get("labels") or {}).get(k) == v for k, v in pairs.items())
        ]

    def apply(self, manifest: Mapping[str, Any]) -> subprocess.CompletedProcess[bytes]:
        snapshot = copy.deepcopy(dict(manifest))
        metadata = snapshot.setdefault("metadata", {})
        normalized, name = _normalize(str(snapshot["kind"])), str(metadata["name"])
        metadata.setdefault("uid", f"uid-{name}")
        if normalized == "Pod":
            snapshot["status"] = {"phase": "Running"}
        self.objects[(normalized, name)] = snapshot
        self.applied.append(snapshot)
        self.events.append(("apply", normalized, name))
        if normalized == "Job":
            pod_name = f"{name}-worker"
            labels = {**(metadata.get("labels") or {}), "job-name": name}
            self.objects[("Pod", pod_name)] = {
                "apiVersion": "v1", "kind": "Pod",
                "metadata": {
                    "name": pod_name, "namespace": "test-ns", "uid": f"uid-{pod_name}", "labels": labels
                },
                "status": {"phase": "Running"},
            }
        return subprocess.CompletedProcess(["apply"], 0, b"", b"")

    def delete(
        self, kind: str, name: str, *, uid: str | None = None, grace_period_s: int | None = None
    ) -> bool:
        del grace_period_s
        normalized = _normalize(kind)
        self.deleted.append((normalized, name))
        self.deleted_calls.append((normalized, name, uid))
        self.events.append(("delete", normalized, name))
        if (normalized, name) in self.delete_failures:
            raise KubernetesError("injected delete failure")
        existing = self.objects.get((normalized, name))
        if existing is None:
            return False
        if uid:
            actual = str((existing.get("metadata") or {}).get("uid") or "")
            if actual != uid:
                raise OwnershipConflictError(f"{kind} {name} UID {actual} does not match expected {uid}")
        del self.objects[(normalized, name)]
        if normalized == "Job":
            pod_keys = [
                key
                for key, obj in self.objects.items()
                if key[0] == "Pod" and ((obj.get("metadata") or {}).get("labels") or {}).get("job-name") == name
            ]
            for key in pod_keys:
                del self.objects[key]
        return True

    def wait(self, kind: str, name: str, condition: str, *, timeout_s: float) -> None:
        del condition, timeout_s
        if self.get(kind, name) is None:
            from orchestrator.execution.kubernetes_client import KubernetesTimeoutError

            raise KubernetesTimeoutError(f"{kind} {name} not found")

    def exec(
        self,
        pod: str,
        argv: Sequence[str],
        *,
        container: str | None = None,
        input_bytes: bytes | None = None,
        timeout_s: float | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        del container
        argv_list = list(argv)
        self.exec_calls.append((pod, argv_list, input_bytes, timeout_s))
        self.events.append(("exec", tuple(argv_list)))
        error = self.exec_errors.get(tuple(argv_list))
        if error is not None:
            raise error
        override = self.exec_overrides.get(tuple(argv_list))
        if override is not None:
            return override
        stdout = b""
        if argv_list[:3] == ["git", "bundle", "list-heads"]:
            stdout = f"{self.base_sha} {_BUNDLE_REF}\n".encode("utf-8")
        elif argv_list[-2:] == ["rev-parse", "HEAD"]:
            stdout = f"{self.head_sha}\n".encode("utf-8")
        return subprocess.CompletedProcess(argv_list, 0, stdout, b"")

    def cp_to_pod(
        self, pod: str, local_path: Path, remote_path: str, *, container: str | None = None
    ) -> None:
        del container
        self.cp_to_calls.append((pod, local_path, remote_path))
        self.events.append(("cp_to_pod", str(local_path), remote_path))

    def cp_from_pod(
        self, pod: str, remote_path: str, local_path: Path, *, container: str | None = None
    ) -> None:
        del container
        self.cp_from_calls.append((pod, remote_path, local_path))
        self.events.append(("cp_from_pod", remote_path, str(local_path)))
        local_path.mkdir(parents=True, exist_ok=True)
        (local_path / "codefury-result.json").write_text("{}", encoding="utf-8")


class FakeJobManager:
    """Recording stand-in for the PVC-building half of the job manager."""

    def __init__(self) -> None:
        self.build_calls: list[dict[str, Any]] = []
        self.ensure_calls: list[dict[str, Any]] = []

    def build_pvc_manifest(
        self, *, name: str, namespace: str, storage_class: str | None, size: str,
        labels: Mapping[str, str], annotations: Mapping[str, str],
    ) -> dict[str, Any]:
        self.build_calls.append({
            "name": name, "namespace": namespace, "storage_class": storage_class, "size": size,
            "labels": dict(labels), "annotations": dict(annotations),
        })
        metadata = {"name": name, "namespace": namespace, "labels": dict(labels), "annotations": dict(annotations)}
        spec = {
            "accessModes": ["ReadWriteOnce"], "storageClassName": storage_class,
            "resources": {"requests": {"storage": size}},
        }
        return {"apiVersion": "v1", "kind": "PersistentVolumeClaim", "metadata": metadata, "spec": spec}

    def ensure_pvc(self, manifest: Mapping[str, Any]) -> dict[str, Any]:
        self.ensure_calls.append(copy.deepcopy(dict(manifest)))
        metadata = {"name": str(manifest["metadata"]["name"]), "uid": "pvc-uid"}
        return {"metadata": metadata, "spec": copy.deepcopy(manifest.get("spec") or {})}


def _manager(
    client: FakeClient | None = None,
    jobs: FakeJobManager | None = None,
    *,
    storage_class: str = "standard",
) -> tuple[KubernetesWorkspaceManager, FakeClient, FakeJobManager]:
    client = client or FakeClient()
    jobs = jobs or FakeJobManager()
    config = WorkspaceConfig(image="codefury-worker:test", storage_class=storage_class)
    manager = KubernetesWorkspaceManager(client, jobs, config, namespace="test-ns")  # type: ignore[arg-type]
    return manager, client, jobs


def _stage_kwargs(tmp_path: Path) -> dict[str, Any]:
    bundle = tmp_path / "base.bundle"
    bundle.write_bytes(b"fake-bundle")
    return {
        "job_name": "job-1", "pvc_name": "job-1-ws", "labels": {"io.codefury.managed": "true"},
        "annotations": {"io.codefury.base-sha": _BASE_SHA}, "bundle_path": bundle, "base_sha": _BASE_SHA,
    }


@pytest.mark.parametrize("storage_class", [None, "", "   "])
def test_workspace_config_requires_storage_class(storage_class: str | None) -> None:
    with pytest.raises(ValueError, match="storage_class"):
        WorkspaceConfig(image="codefury-worker:test", storage_class=storage_class)


def test_stage_happy_path_argv_sequence_and_pod_deleted(tmp_path: Path) -> None:
    manager, client, jobs = _manager()
    kwargs = _stage_kwargs(tmp_path)
    pvc = manager.stage(**kwargs)

    assert pvc["metadata"] == {"name": "job-1-ws", "uid": "pvc-uid"}
    assert (jobs.build_calls[0]["storage_class"], jobs.build_calls[0]["namespace"]) == ("standard", "test-ns")
    assert len(jobs.ensure_calls) == 1 and jobs.ensure_calls[0]["spec"]["storageClassName"] == "standard"
    pod_manifest = client.applied[0]
    pod_spec = pod_manifest["spec"]
    assert pod_manifest["metadata"]["name"] == "job-1-stage"
    assert pod_manifest["metadata"]["labels"]["io.codefury.helper"] == "stage"
    assert (pod_spec["restartPolicy"], pod_spec["automountServiceAccountToken"]) == ("Never", False)
    assert pod_spec["volumes"][0]["persistentVolumeClaim"]["claimName"] == "job-1-ws"
    fetch_argv = (
        "git", "-C", _REPO_DIR, "fetch", "--quiet", "--no-tags", _BUNDLE_REMOTE,
        f"{_BUNDLE_REF}:refs/codefury/base",
    )
    expected_events: list[tuple[Any, ...]] = [
        ("apply", "Pod", "job-1-stage"),
        ("exec", ("mkdir", "-p", "/codefury-data/input", _REPO_DIR, "/codefury-data/output")),
        ("exec", ("python", "-c", "import shutil; from pathlib import Path; shutil.rmtree('/codefury-data/output', ignore_errors=True); Path('/codefury-data/output').mkdir(parents=True, exist_ok=True)")),
        ("cp_to_pod", str(kwargs["bundle_path"]), _BUNDLE_REMOTE),
        ("exec", ("git", "bundle", "list-heads", _BUNDLE_REMOTE)),
        ("exec", ("git", "init", "--quiet", _REPO_DIR)),
        ("exec", fetch_argv),
        ("exec", ("git", "-C", _REPO_DIR, "checkout", "--detach", _BASE_SHA)),
        ("exec", ("git", "-C", _REPO_DIR, "config", "user.name", "CodeFury Worker")),
        ("exec", ("git", "-C", _REPO_DIR, "config", "user.email", "worker@codefury.invalid")),
        ("exec", ("git", "-C", _REPO_DIR, "rev-parse", "HEAD")),
        ("delete", "Pod", "job-1-stage"),
    ]
    assert client.events == expected_events
    assert all(call[0] == "job-1-stage" for call in client.exec_calls)
    assert client.cp_to_calls == [("job-1-stage", kwargs["bundle_path"], _BUNDLE_REMOTE)]
    assert client.get("pod", "job-1-stage") is None


def test_stage_missing_storage_class_fails_before_pvc(tmp_path: Path) -> None:
    manager, client, jobs = _manager(storage_class="missing-sc")
    with pytest.raises(KubernetesError, match="StorageClass.*missing-sc"):
        manager.stage(**_stage_kwargs(tmp_path))

    assert (jobs.build_calls, jobs.ensure_calls, client.applied, client.exec_calls) == ([], [], [], [])


def test_stage_head_mismatch_raises_and_deletes_pod(tmp_path: Path) -> None:
    manager, client, _jobs = _manager(FakeClient(head_sha="f" * 40))
    with pytest.raises(KubernetesError, match="does not match base SHA"):
        manager.stage(**_stage_kwargs(tmp_path))

    assert ("Pod", "job-1-stage") in client.deleted and client.get("pod", "job-1-stage") is None


def test_stage_exec_failure_deletes_pod_before_copy(tmp_path: Path) -> None:
    client = FakeClient()
    mkdir_argv = ["mkdir", "-p", "/codefury-data/input", _REPO_DIR, "/codefury-data/output"]
    client.exec_overrides[tuple(mkdir_argv)] = subprocess.CompletedProcess(mkdir_argv, 1, b"", b"mkdir boom")
    manager, _client, _jobs = _manager(client)
    with pytest.raises(KubernetesError, match="exit 1.*mkdir boom"):
        manager.stage(**_stage_kwargs(tmp_path))

    assert ("Pod", "job-1-stage") in client.deleted and client.get("pod", "job-1-stage") is None
    assert client.cp_to_calls == []


def test_collect_copies_output_and_deletes_pod(tmp_path: Path) -> None:
    manager, client, _jobs = _manager()
    dest_dir = tmp_path / "collected"
    result = manager.collect(
        job_name="job-1", pvc_name="job-1-ws", labels={"io.codefury.managed": "true"}, dest_dir=dest_dir
    )

    assert result == dest_dir / "output" and (result / "codefury-result.json").is_file()
    assert client.cp_from_calls == [("job-1-collect", "/codefury-out", dest_dir / "output")]
    manifest = client.applied[0]
    mount = manifest["spec"]["containers"][0]["volumeMounts"][0]
    assert manifest["metadata"]["labels"]["io.codefury.helper"] == "collect"
    assert mount == {"name": "workspace", "mountPath": "/codefury-out", "subPath": "output", "readOnly": True}
    assert ("Pod", "job-1-collect") in client.deleted and client.get("pod", "job-1-collect") is None


def test_helper_pod_manifest_sets_fs_group() -> None:
    manifest = build_helper_pod_manifest(
        name="job-1-stage",
        namespace="test-ns",
        image="codefury-worker:test",
        pull_policy="IfNotPresent",
        worker_uid=10001,
        labels={"io.codefury.managed": "true"},
        pvc_name="job-1-ws",
        mount_path="/codefury-data",
    )
    assert manifest["spec"]["securityContext"]["fsGroup"] == 10001
    assert manifest["spec"]["serviceAccountName"] == "codefury-worker"
