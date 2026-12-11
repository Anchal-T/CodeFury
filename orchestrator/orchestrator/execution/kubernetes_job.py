"""Ensure and verify per-execution Kubernetes Jobs by deterministic identity."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from typing import Any

from orchestrator.execution.kubernetes_client import (
    KubectlClient,
    KubernetesError,
    OwnershipConflictError,
)
from orchestrator.execution.kubernetes_manifests import (
    ANNOTATION_SPEC_HASH,
    KIND_JOB,
    KIND_POD,
    LABEL_EXECUTION_ID,
    LABEL_MANAGED,
    LABEL_SERVICE_ID,
    canonicalize_quantities,
    safe_label_value,
    spec_hash,
)

__all__ = [
    "ANNOTATION_SPEC_HASH",
    "KIND_JOB",
    "KIND_POD",
    "LABEL_EXECUTION_ID",
    "LABEL_MANAGED",
    "LABEL_SERVICE_ID",
    "KubernetesJobManager",
]


def _parse_applied(stdout: Any, name: str) -> dict[str, Any] | None:
    text = (
        stdout.decode("utf-8", errors="replace")
        if isinstance(stdout, bytes)
        else str(stdout or "")
    )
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


def _manifest_name(manifest: Mapping[str, Any]) -> str:
    return str(_metadata(manifest).get("name") or "")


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


class KubernetesJobManager:
    """Create-or-verify Jobs; never modify a Job owned by another execution."""

    def __init__(self, client: KubectlClient) -> None:
        self._client = client

    @property
    def client(self) -> KubectlClient:
        return self._client

    def ensure_job(
        self, manifest: Mapping[str, Any]
    ) -> tuple[dict[str, Any], bool]:
        return self._ensure(manifest)

    def get_job(self, name: str) -> dict[str, Any] | None:
        return self._client.get(KIND_JOB, name)

    def job_uid(self, job: Mapping[str, Any]) -> str:
        return str(_metadata(job).get("uid") or "")

    def list_owned_jobs(self, service_id: str) -> list[dict[str, Any]]:
        selector = (
            f"io.codefury.managed=true,"
            f"io.codefury.service_id={safe_label_value(service_id)}"
        )
        return self._client.list(KIND_JOB, selector=selector)

    def list_job_pods(self, job_name: str) -> list[dict[str, Any]]:
        return self._client.list(KIND_POD, selector=f"job-name={job_name}")

    def delete_job(self, name: str, *, uid: str | None = None) -> bool:
        return self._client.delete(KIND_JOB, name, uid=uid)

    def _ensure(
        self, manifest: Mapping[str, Any]
    ) -> tuple[dict[str, Any], bool]:
        name = _manifest_name(manifest)
        existing = self._client.get(KIND_JOB, name)
        if existing is not None:
            self._verify_job(existing, manifest)
            return existing, False
        try:
            applied = self._client.apply(manifest)
        except KubernetesError:
            existing = self._client.get(KIND_JOB, name)
            if existing is None:
                raise
            self._verify_job(existing, manifest)
            return existing, False
        created = _parse_applied(applied.stdout, name)
        if created is not None:
            self._verify_job(created, manifest)
            return created, True
        created = self._client.get(KIND_JOB, name)
        if created is None:
            self._client.apply(manifest)
            created = self._client.get(KIND_JOB, name)
        if created is None:
            raise KubernetesError(f"Job {name!r} was not visible after apply")
        self._verify_job(created, manifest)
        return created, True

    @staticmethod
    def _verify_job(
        existing: Mapping[str, Any], manifest: Mapping[str, Any]
    ) -> None:
        name = _manifest_name(manifest)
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
        if spec_hash(_normalized_live_spec(existing)) != _annotations(
            manifest
        ).get(ANNOTATION_SPEC_HASH):
            raise OwnershipConflictError(
                f"Job {name!r} pod spec drifted from the desired manifest"
            )
