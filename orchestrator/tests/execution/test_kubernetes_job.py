"""Unit tests for Kubernetes Job/PVC naming, manifests, and the manager."""

from __future__ import annotations

import copy
import re
import subprocess
from collections.abc import Mapping
from typing import Any

import pytest
from orchestrator.execution.kubernetes_client import KubectlClient, OwnershipConflictError
from orchestrator.execution.kubernetes_job import (
    ANNOTATION_SPEC_HASH,
    KIND_JOB,
    KIND_POD,
    KIND_PVC,
    LABEL_EXECUTION_ID,
    LABEL_MANAGED,
    LABEL_SERVICE_ID,
    KubernetesJobManager,
    build_job_manifest,
    build_pvc_manifest,
    job_name_for,
    pvc_name_for,
    safe_label_value,
    spec_hash,
)

_DNS_RE = re.compile(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$")
_BASE_SHA = "deadbeefcafe1234"
_LABELS = {LABEL_MANAGED: "true", LABEL_SERVICE_ID: "svc1"}


def _job_manifest(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "name": "cf-svc1-exec1", "namespace": "test-ns", "image": "example/worker:1.0",
        "pull_policy": "IfNotPresent", "pvc_name": "cf-svc1-exec1-ws", "labels": dict(_LABELS),
        "annotations": {"example.com/owner": "test"}, "base_sha": _BASE_SHA,
        "active_deadline_s": 3600, "termination_grace_s": 45, "cpu_request": "250m",
        "cpu_limit": "1", "memory_request": "256Mi", "memory_limit": "512Mi",
        "ephemeral_storage": "2Gi",
    }
    kwargs.update(overrides)
    return build_job_manifest(**kwargs)


def _pod_spec(manifest: dict[str, Any]) -> dict[str, Any]:
    return manifest["spec"]["template"]["spec"]


def _pvc_manifest(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "name": "cf-svc1-exec1-ws", "namespace": "test-ns", "storage_class": "fast-ssd",
        "size": "1Gi", "annotations": {},
        "labels": {LABEL_MANAGED: "true", LABEL_EXECUTION_ID: "exec1", LABEL_SERVICE_ID: "svc1"},
    }
    kwargs.update(overrides)
    return build_pvc_manifest(**kwargs)


def _cond(kind: str, status: str = "True") -> dict[str, str]:
    return {"type": kind, "status": status}


class FakeStoreClient(KubectlClient):
    """In-memory object store behind the client's get/apply/list/delete API."""

    def __init__(self) -> None:
        super().__init__(context="test-context", namespace="test-ns")
        self.store: dict[tuple[str, str], dict[str, Any]] = {}
        self.applied: list[dict[str, Any]] = []
        self.delete_calls: list[tuple[str, str, str | None]] = []
        self.list_calls: list[tuple[str, str | None]] = []
        self._uid_counter = 0

    def get(self, kind: str, name: str) -> dict[str, Any] | None:
        stored = self.store.get((kind, name))
        return copy.deepcopy(stored) if stored is not None else None

    def apply(self, manifest: Mapping[str, Any]) -> subprocess.CompletedProcess[bytes]:
        snapshot = copy.deepcopy(dict(manifest))
        self.applied.append(snapshot)
        metadata = snapshot.setdefault("metadata", {})
        if not metadata.get("uid"):
            self._uid_counter += 1
            metadata["uid"] = f"uid-{self._uid_counter}"
        self.store[(str(snapshot["kind"]), str(metadata["name"]))] = snapshot
        return subprocess.CompletedProcess(["apply"], 0, b"", b"")

    def list(self, kind: str, *, selector: str | None = None) -> list[dict[str, Any]]:  # noqa: A003
        self.list_calls.append((kind, selector))
        return [copy.deepcopy(obj) for (k, _), obj in self.store.items() if k == kind]

    def delete(self, kind: str, name: str, *, uid: str | None = None,
               grace_period_s: int | None = None) -> bool:
        self.delete_calls.append((kind, name, uid))
        existing = self.store.get((kind, name))
        if existing is None:
            return False
        if uid:
            actual = str((existing.get("metadata") or {}).get("uid") or "")
            if actual != uid:
                raise OwnershipConflictError(f"{kind} {name} uid mismatch")
        del self.store[(kind, name)]
        return True


def _manager() -> tuple[KubernetesJobManager, FakeStoreClient]:
    client = FakeStoreClient()
    return KubernetesJobManager(client), client


def test_job_and_pvc_names_basic_variants() -> None:
    assert job_name_for("svc-a", "exec-1") == job_name_for("svc-a", "exec-1") == "cf-svc-a-exec-1"
    assert job_name_for(None, "exec-9") == job_name_for("", "exec-9") == "cf-exec-9"
    assert pvc_name_for("cf-svc-a-exec-1") == "cf-svc-a-exec-1-ws"


@pytest.mark.parametrize("service_id,component", [
    ("Svc_With..Weird__Chars//" + "x" * 80, "Exec_Component.With.Dots"),
    ("a" * 200, "b" * 200),
    ("UPPER_case-123", "MiXeD.Component_456"),
    ("svc/../../etc", "exec component with spaces"),
])
def test_job_name_dns_safe_and_bounded_for_weird_ids(service_id: str, component: str) -> None:
    name = job_name_for(service_id, component)
    assert len(name) <= 63 and _DNS_RE.match(name), name
    long_pvc = pvc_name_for(name)
    assert len(long_pvc) <= 63 and _DNS_RE.match(long_pvc), long_pvc


def test_safe_label_value_keeps_valid_and_hashes_the_rest_stably() -> None:
    assert safe_label_value("svc-1") == "svc-1"
    assert safe_label_value("a" * 63) == "a" * 63
    long_id = "task-" + "x" * 100
    hashed = safe_label_value(long_id)
    assert len(hashed) <= 63 and hashed.startswith("sha256-")
    assert hashed == safe_label_value(long_id) != safe_label_value(long_id + "y")
    invalid = safe_label_value("bad/value! with spaces")
    assert invalid.startswith("sha256-") and len(invalid) <= 63


def test_spec_hash_stable_across_dict_key_ordering() -> None:
    first = {"a": 1, "nested": {"x": [1, 2], "y": {"p": 1, "q": 2}}}
    reordered = {"nested": {"y": {"q": 2, "p": 1}, "x": [1, 2]}, "a": 1}
    assert spec_hash(first) == spec_hash(reordered)
    assert spec_hash(first) != spec_hash({"a": 2})


def test_job_manifest_job_and_pod_spec_fields() -> None:
    manifest = _job_manifest()
    spec, pod_spec = manifest["spec"], _pod_spec(manifest)
    assert (spec["backoffLimit"], spec["completions"], spec["parallelism"]) == (0, 1, 1)
    assert spec["activeDeadlineSeconds"] == 3600
    assert pod_spec["terminationGracePeriodSeconds"] == 45
    assert "terminationGracePeriodSeconds" not in spec
    assert pod_spec["restartPolicy"] == "Never"
    assert pod_spec["automountServiceAccountToken"] is False


def test_job_manifest_container_hardening_and_worker_uid() -> None:
    pod_spec = _pod_spec(_job_manifest())
    containers = [*pod_spec["initContainers"], *pod_spec["containers"]]
    assert len(containers) == 2
    for container in containers:
        security = container["securityContext"]
        assert security["runAsNonRoot"] is True and security["runAsUser"] == 10001
        assert security["allowPrivilegeEscalation"] is False
        assert security["capabilities"]["drop"] == ["ALL"]
        assert security["readOnlyRootFilesystem"] is True
    assert pod_spec["securityContext"]["runAsNonRoot"] is True
    custom = _pod_spec(_job_manifest(worker_uid=2000))
    assert custom["containers"][0]["securityContext"]["runAsUser"] == 2000
    assert custom["securityContext"]["runAsUser"] == 2000


def test_job_manifest_volume_mounts_use_repo_output_input_subpaths() -> None:
    pod_spec = _pod_spec(_job_manifest())
    mounts = {m["subPath"]: m for m in pod_spec["containers"][0]["volumeMounts"]}
    assert set(mounts) == {"repo", "output", "input"}
    assert mounts["repo"]["mountPath"] == "/workspace"
    assert mounts["output"]["mountPath"] == "/tmp"
    assert mounts["input"]["mountPath"] == "/codefury-input" and mounts["input"]["readOnly"] is True
    init_subpaths = {m["subPath"] for m in pod_spec["initContainers"][0]["volumeMounts"]}
    assert init_subpaths == {"repo"}
    assert pod_spec["volumes"][0]["persistentVolumeClaim"]["claimName"] == "cf-svc1-exec1-ws"


def test_job_manifest_resources_from_args_and_optional_ephemeral() -> None:
    pod_spec = _pod_spec(_job_manifest())
    # Quantities canonicalize to the form the apiserver stores (bytes for
    # memory, whole cores when exact) so live-spec hash verification matches.
    expected = {
        "requests": {
            "cpu": "250m",
            "memory": str(256 * 1024**2),
            "ephemeral-storage": str(2 * 1024**3),
        },
        "limits": {
            "cpu": "1",
            "memory": str(512 * 1024**2),
            "ephemeral-storage": str(2 * 1024**3),
        },
    }
    for container in [*pod_spec["initContainers"], *pod_spec["containers"]]:
        assert container["resources"] == expected
    bare = _pod_spec(_job_manifest(ephemeral_storage=None))["containers"][0]["resources"]
    assert "ephemeral-storage" not in bare["requests"] and "ephemeral-storage" not in bare["limits"]


def test_job_manifest_init_env_and_spec_hash_annotation() -> None:
    manifest = _job_manifest()
    env = {e["name"]: e["value"] for e in _pod_spec(manifest)["initContainers"][0]["env"]}
    assert env["CODEFURY_EXPECTED_SHA"] == env["BASE_SHA"] == _BASE_SHA
    annotation = manifest["metadata"]["annotations"][ANNOTATION_SPEC_HASH]
    assert annotation == spec_hash(_pod_spec(manifest))
    assert annotation == _job_manifest()["metadata"]["annotations"][ANNOTATION_SPEC_HASH]
    other = _job_manifest(image="example/worker:2.0")
    assert other["metadata"]["annotations"][ANNOTATION_SPEC_HASH] != annotation


def test_build_pvc_manifest_with_and_without_storage_class() -> None:
    with_class = _pvc_manifest()
    assert with_class["kind"] == KIND_PVC
    assert with_class["spec"]["storageClassName"] == "fast-ssd"
    assert with_class["spec"]["accessModes"] == ["ReadWriteOnce"]
    assert with_class["spec"]["resources"]["requests"]["storage"] == "1Gi"
    assert "storageClassName" not in _pvc_manifest(storage_class=None)["spec"]


def test_ensure_job_creates_reuses_and_conflicts_on_changed_hash() -> None:
    manager, client = _manager()
    manifest = _job_manifest()
    created, was_created = manager.ensure_job(manifest)
    assert was_created is True and created["metadata"]["name"] == manifest["metadata"]["name"]
    reused, was_created_again = manager.ensure_job(manifest)
    assert was_created_again is False and reused["metadata"]["uid"] == created["metadata"]["uid"]
    assert len(client.applied) == 1
    with pytest.raises(OwnershipConflictError, match="spec-hash"):
        manager.ensure_job(_job_manifest(image="example/worker:2.0"))


def test_ensure_pvc_creates_reuses_and_detects_storage_class_drift() -> None:
    manager, client = _manager()
    pvc = manager.ensure_pvc(_pvc_manifest())
    assert pvc["spec"]["storageClassName"] == "fast-ssd"
    assert manager.ensure_pvc(_pvc_manifest())["metadata"]["uid"] == pvc["metadata"]["uid"]
    assert len(client.applied) == 1
    with pytest.raises(OwnershipConflictError, match="storageClassName"):
        manager.ensure_pvc(_pvc_manifest(storage_class="slow-hdd"))


@pytest.mark.parametrize("job,expected", [
    ({"status": {"conditions": [_cond("Complete")]}}, "complete"),
    ({"status": {"conditions": [_cond("Failed")]}}, "failed"),
    ({"status": {"conditions": [_cond("Complete"), _cond("Failed")]}}, "failed"),
    ({"status": {"active": 2}}, "running"),
    ({"status": {"succeeded": 1}}, "complete"),
    ({"status": {"failed": 1}}, "failed"),
    ({"status": {"conditions": [_cond("Complete", "False")], "active": 1}}, "running"),
    ({}, "pending"),
    ({"status": {}}, "pending"),
])
def test_job_phase_mapping(job: dict[str, Any], expected: str) -> None:
    manager, _client = _manager()
    assert manager.job_phase(job) == expected


def test_list_owned_jobs_selector_contains_service_id() -> None:
    manager, client = _manager()
    manager.list_owned_jobs("svc-123")
    kind, selector = client.list_calls[-1]
    assert kind == KIND_JOB and selector is not None
    assert f"{LABEL_MANAGED}=true" in selector and f"{LABEL_SERVICE_ID}=svc-123" in selector
    long_id = "svc/" + "x" * 100
    manager.list_owned_jobs(long_id)
    assert f"{LABEL_SERVICE_ID}={safe_label_value(long_id)}" in (client.list_calls[-1][1] or "")


def test_manager_get_list_pods_and_job_uid() -> None:
    manager, client = _manager()
    assert manager.get_job("missing") is None and manager.get_pvc("missing") is None
    manager.ensure_job(_job_manifest())
    assert manager.get_job("cf-svc1-exec1") is not None
    manager.list_job_pods("cf-svc1-exec1")
    assert client.list_calls[-1] == (KIND_POD, "job-name=cf-svc1-exec1")
    assert manager.job_uid({"metadata": {"uid": "u-1"}}) == "u-1"
    assert manager.job_uid({"metadata": {}}) == manager.job_uid({}) == ""


def test_delete_job_forwards_uid_verification() -> None:
    manager, client = _manager()
    created, _was_created = manager.ensure_job(_job_manifest())
    uid = manager.job_uid(created)
    assert uid
    with pytest.raises(OwnershipConflictError):
        manager.delete_job("cf-svc1-exec1", uid="wrong-uid")
    assert manager.get_job("cf-svc1-exec1") is not None
    assert manager.delete_job("cf-svc1-exec1", uid=uid) is True
    assert client.delete_calls[-1] == (KIND_JOB, "cf-svc1-exec1", uid)
    assert manager.get_job("cf-svc1-exec1") is None


def test_job_names_distinguish_services_sharing_prefix() -> None:
    first = job_name_for("abcdefghijkl" + "A" * 20, "exec1")
    second = job_name_for("abcdefghijkl" + "B" * 20, "exec1")
    assert first != second
    assert _DNS_RE.fullmatch(first) and len(first) <= 63


def test_ensure_job_recovers_lost_apply_response() -> None:
    from orchestrator.execution.kubernetes_client import KubernetesError

    manager, client = _manager()
    manifest = _job_manifest()
    real_apply = client.apply

    def losing_apply(m: Any) -> Any:
        real_apply(m)
        raise KubernetesError("lost response after apply")

    client.apply = losing_apply  # type: ignore[method-assign]
    job, created = manager.ensure_job(manifest)
    assert created is False
    assert job["metadata"]["name"] == manifest["metadata"]["name"]


def test_ensure_job_rejects_identity_mismatch() -> None:
    manager, client = _manager()
    manifest = _job_manifest()
    manager.ensure_job(manifest)
    stored = client.store[("Job", manifest["metadata"]["name"])]
    stored["metadata"]["annotations"]["io.codefury.request-hash"] = "f" * 64
    trusted = dict(manifest)
    trusted["metadata"] = {
        **manifest["metadata"],
        "annotations": {
            **manifest["metadata"]["annotations"],
            "io.codefury.request-hash": "a" * 64,
        },
    }
    with pytest.raises(OwnershipConflictError):
        manager.ensure_job(trusted)


def test_ensure_job_detects_live_spec_drift_despite_annotation() -> None:
    manager, client = _manager()
    manifest = _job_manifest()
    job, created = manager.ensure_job(manifest)
    assert created is True
    # Apiserver-defaulted fields do not count as drift.
    stored = client.store[("Job", manifest["metadata"]["name"])]
    stored["spec"]["template"]["spec"]["dnsPolicy"] = "ClusterFirst"
    stored["spec"]["template"]["spec"]["containers"][0][
        "terminationMessagePath"
    ] = "/dev/termination-log"
    again, created_again = manager.ensure_job(manifest)
    assert created_again is False and again["metadata"]["name"] == job["metadata"]["name"]
    # A mutated image is drift even though the annotation is preserved.
    stored["spec"]["template"]["spec"]["containers"][0]["image"] = "evil:latest"
    with pytest.raises(OwnershipConflictError, match="drifted"):
        manager.ensure_job(manifest)


def test_pod_security_context_sets_fs_group_for_pvc_access() -> None:
    pod_spec = _pod_spec(_job_manifest())
    # fsGroup lets the non-root UID write a freshly provisioned RWO volume
    # whose root directory is root-owned by the provisioner.
    assert pod_spec["securityContext"]["fsGroup"] == 10001
    assert pod_spec["securityContext"]["runAsUser"] == 10001


def test_effective_resource_limits_clamps_to_request_resources() -> None:
    from orchestrator.execution.kubernetes_manifests import (
        effective_resource_limits,
    )

    # Per-request caps below the configured limits win.
    assert effective_resource_limits(
        cpu_request="250m", cpu_limit="1", memory_request="256Mi",
        memory_limit="1Gi", cpu_millicores=100, memory_bytes=128 * 1024**2,
    ) == ("100m", "100m", str(128 * 1024**2), str(128 * 1024**2))
    # Configured requests above the effective limit clamp down to it.
    assert effective_resource_limits(
        cpu_request="4", cpu_limit="1", memory_request="2Gi",
        memory_limit="1Gi", cpu_millicores=None, memory_bytes=None,
    ) == ("1000m", "1000m", str(1024**3), str(1024**3))


def test_pod_security_context_fs_group_follows_worker_uid() -> None:
    pod_spec = _pod_spec(_job_manifest(worker_uid=12345))
    assert pod_spec["securityContext"]["fsGroup"] == 12345
    assert pod_spec["securityContext"]["runAsUser"] == 12345
