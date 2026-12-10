"""Reconcile per-execution Kubernetes Jobs and PVCs by deterministic identity."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping
from typing import Any

from orchestrator.execution.kubernetes_client import (
    KubectlClient,
    KubernetesError,
    OwnershipConflictError,
)
from orchestrator.execution.kubernetes_manifests import (
    ANNOTATION_BASE_SHA,
    ANNOTATION_SPEC_HASH,
    DEFAULT_WORKER_UID,
    KIND_JOB,
    KIND_POD,
    KIND_PVC,
    LABEL_EXECUTION_ID,
    LABEL_MANAGED,
    LABEL_SERVICE_ID,
    JobPhase,
    build_job_manifest,
    build_pvc_manifest,
    canonicalize_quantities,
    job_name_for,
    pvc_name_for,
    safe_label_value,
    spec_hash,
)

__all__ = [
    "ANNOTATION_BASE_SHA",
    "ANNOTATION_SPEC_HASH",
    "DEFAULT_WORKER_UID",
    "KIND_JOB",
    "KIND_POD",
    "KIND_PVC",
    "LABEL_EXECUTION_ID",
    "LABEL_MANAGED",
    "LABEL_SERVICE_ID",
    "JobPhase",
    "KubernetesJobManager",
    "build_job_manifest",
    "build_pvc_manifest",
    "job_name_for",
    "pvc_name_for",
    "safe_label_value",
    "spec_hash",
]


def _normalized_live_spec(job: Mapping[str, Any]) -> dict[str, Any]:
    """Strip apiserver-defaulted fields before hashing the live pod spec."""
    spec = job.get("spec") or {}
    template = spec.get("template") or {} if isinstance(spec, Mapping) else {}
    live = copy.deepcopy(template.get("spec") or {})
    if not isinstance(live, dict):
        return {}
    for key in ("dnsPolicy", "schedulerName", "serviceAccount"):
        live.pop(key, None)
    for field in ("containers", "initContainers"):
        for container in live.get(field) or []:
            if isinstance(container, dict):
                container.pop("terminationMessagePath", None)
                container.pop("terminationMessagePolicy", None)
    return canonicalize_quantities(live)


def _parse_applied(stdout: Any, name: str) -> dict[str, Any] | None:
    text = stdout.decode("utf-8", errors="replace") if isinstance(stdout, bytes) else str(stdout or "")
    try:
        parsed = json.loads(text)
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    if str((parsed.get("metadata") or {}).get("name") or "") != name:
        return None
    return parsed


def _metadata(obj: Mapping[str, Any]) -> Mapping[str, Any]:
    metadata = obj.get("metadata")
    return metadata if isinstance(metadata, Mapping) else {}


def _labels(obj: Mapping[str, Any]) -> Mapping[str, Any]:
    labels = _metadata(obj).get("labels")
    return labels if isinstance(labels, Mapping) else {}


def _annotations(obj: Mapping[str, Any]) -> Mapping[str, Any]:
    annotations = _metadata(obj).get("annotations")
    return annotations if isinstance(annotations, Mapping) else {}


def _manifest_name(manifest: Mapping[str, Any], kind: str) -> str:
    name = _metadata(manifest).get("name")
    if not name:
        raise KubernetesError(f"{kind} manifest is missing metadata.name")
    return str(name)


def _requested_storage(pvc_spec: Mapping[str, Any]) -> Any:
    resources = pvc_spec.get("resources")
    if not isinstance(resources, Mapping):
        return None
    requests = resources.get("requests")
    if not isinstance(requests, Mapping):
        return None
    return requests.get("storage")


def _status_count(status: Mapping[str, Any], key: str) -> int:
    try:
        return int(status.get(key) or 0)
    except (TypeError, ValueError):
        return 0


class KubernetesJobManager:
    """Reconcile owned Jobs and PVCs without mutating drifted objects."""

    def __init__(self, client: KubectlClient) -> None:
        self._client = client

    @property
    def client(self) -> KubectlClient:
        return self._client

    def build_pvc_manifest(
        self,
        *,
        name: str,
        namespace: str,
        storage_class: str | None,
        size: str,
        labels: Mapping[str, str],
        annotations: Mapping[str, str],
    ) -> dict[str, Any]:
        """Delegate to the module-level PVC manifest builder."""
        return build_pvc_manifest(
            name=name,
            namespace=namespace,
            storage_class=storage_class,
            size=size,
            labels=labels,
            annotations=annotations,
        )

    def ensure_pvc(self, manifest: Mapping[str, Any]) -> dict[str, Any]:
        pvc, _created = self._ensure(KIND_PVC, manifest, self._verify_pvc)
        return pvc

    def ensure_job(
        self, manifest: Mapping[str, Any]
    ) -> tuple[dict[str, Any], bool]:
        return self._ensure(KIND_JOB, manifest, self._verify_job)

    def get_job(self, name: str) -> dict[str, Any] | None:
        return self._client.get(KIND_JOB, name)

    def get_pvc(self, name: str) -> dict[str, Any] | None:
        return self._client.get(KIND_PVC, name)

    def job_uid(self, job: Mapping[str, Any]) -> str:
        return str(_metadata(job).get("uid") or "")

    def job_phase(self, job: Mapping[str, Any]) -> JobPhase:
        status = job.get("status")
        if not isinstance(status, Mapping):
            return "pending"
        conditions = status.get("conditions")
        has_complete = False
        has_failed = False
        if isinstance(conditions, list):
            for condition in conditions:
                if not isinstance(condition, Mapping):
                    continue
                if condition.get("status") != "True":
                    continue
                if condition.get("type") == "Failed":
                    has_failed = True
                elif condition.get("type") == "Complete":
                    has_complete = True
        if has_failed:
            return "failed"
        if has_complete:
            return "complete"
        if _status_count(status, "active") > 0:
            return "running"
        if _status_count(status, "succeeded") > 0:
            return "complete"
        if _status_count(status, "failed") > 0:
            return "failed"
        return "pending"

    def list_owned_jobs(self, service_id: str) -> list[dict[str, Any]]:
        selector = (
            f"{LABEL_MANAGED}=true,"
            f"{LABEL_SERVICE_ID}={safe_label_value(service_id)}"
        )
        return self._client.list(KIND_JOB, selector=selector)

    def list_job_pods(self, job_name: str) -> list[dict[str, Any]]:
        return self._client.list(KIND_POD, selector=f"job-name={job_name}")

    def delete_job(self, name: str, *, uid: str | None = None) -> bool:
        return self._client.delete(KIND_JOB, name, uid=uid)

    def delete_pvc(self, name: str, *, uid: str | None = None) -> bool:
        return self._client.delete(KIND_PVC, name, uid=uid)

    def _ensure(
        self,
        kind: str,
        manifest: Mapping[str, Any],
        verify: Callable[[Mapping[str, Any], Mapping[str, Any]], None],
    ) -> tuple[dict[str, Any], bool]:
        name = _manifest_name(manifest, kind)
        existing = self._client.get(kind, name)
        if existing is not None:
            verify(existing, manifest)
            return existing, False
        try:
            applied = self._client.apply(manifest)
        except KubernetesError:
            existing = self._client.get(kind, name)
            if existing is None:
                raise
            verify(existing, manifest)
            return existing, False
        created = _parse_applied(applied.stdout, name)
        if created is not None:
            verify(created, manifest)
            return created, True
        created = self._client.get(kind, name)
        if created is None:
            self._client.apply(manifest)
            created = self._client.get(kind, name)
        if created is None:
            raise KubernetesError(f"{kind} {name!r} was not visible after apply")
        return created, True

    @staticmethod
    def _verify_pvc(
        existing: Mapping[str, Any], manifest: Mapping[str, Any]
    ) -> None:
        name = _manifest_name(manifest, KIND_PVC)
        existing_labels = _labels(existing)
        desired_labels = _labels(manifest)
        for key, expected in desired_labels.items():
            if existing_labels.get(key) != expected:
                raise OwnershipConflictError(
                    f"PersistentVolumeClaim {name!r} label {key!r} does not "
                    f"match the desired manifest "
                    f"(existing={existing_labels.get(key)!r}, "
                    f"desired={expected!r})"
                )
        existing_spec = existing.get("spec")
        desired_spec = manifest.get("spec")
        existing_spec = existing_spec if isinstance(existing_spec, Mapping) else {}
        desired_spec = desired_spec if isinstance(desired_spec, Mapping) else {}
        if existing_spec.get("storageClassName") != desired_spec.get(
            "storageClassName"
        ):
            raise OwnershipConflictError(
                f"PersistentVolumeClaim {name!r} storageClassName does not "
                f"match the desired manifest "
                f"(existing={existing_spec.get('storageClassName')!r}, "
                f"desired={desired_spec.get('storageClassName')!r})"
            )
        if _requested_storage(existing_spec) != _requested_storage(desired_spec):
            raise OwnershipConflictError(
                f"PersistentVolumeClaim {name!r} storage request does not "
                f"match the desired manifest "
                f"(existing={_requested_storage(existing_spec)!r}, "
                f"desired={_requested_storage(desired_spec)!r})"
            )

    @staticmethod
    def _verify_job(
        existing: Mapping[str, Any], manifest: Mapping[str, Any]
    ) -> None:
        name = _manifest_name(manifest, KIND_JOB)
        existing_labels = _labels(existing)
        for key, expected in _labels(manifest).items():
            if existing_labels.get(key) != expected:
                raise OwnershipConflictError(
                    f"Job {name!r} label {key!r} does not match the desired "
                    f"manifest (existing={existing_labels.get(key)!r}, "
                    f"desired={expected!r})"
                )
        existing_annotations = _annotations(existing)
        for key, expected in _annotations(manifest).items():
            if existing_annotations.get(key) != expected:
                raise OwnershipConflictError(
                    f"Job {name!r} annotation {key!r} does not match the "
                    f"desired manifest (existing={existing_annotations.get(key)!r}, "
                    f"desired={expected!r})"
                )
        live_spec = _normalized_live_spec(existing)
        if spec_hash(live_spec) != _annotations(manifest).get(ANNOTATION_SPEC_HASH):
            raise OwnershipConflictError(
                f"Job {name!r} pod spec drifted from the desired manifest"
            )
