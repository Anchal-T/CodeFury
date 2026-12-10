"""Manifest builders and identity naming for Kubernetes executions."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any, Literal

from orchestrator.config_models import parse_cpu_millicores, parse_memory_bytes

LABEL_MANAGED = "io.codefury.managed"
LABEL_EXECUTION_ID = "io.codefury.execution_id"
LABEL_SERVICE_ID = "io.codefury.service_id"
ANNOTATION_SPEC_HASH = "io.codefury.spec-hash"
ANNOTATION_BASE_SHA = "io.codefury.base-sha"

KIND_JOB = "Job"
KIND_POD = "Pod"
KIND_PVC = "PersistentVolumeClaim"

DEFAULT_WORKER_UID = 10001

JobPhase = Literal["pending", "running", "complete", "failed"]

_DNS1123_MAX_LENGTH = 63
_LABEL_VALUE_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9\-._]*[A-Za-z0-9])?")
_DNS_INVALID_RE = re.compile(r"[^a-z0-9-]")
_DNS_HYPHEN_RUN_RE = re.compile(r"-+")

_VERIFY_CHECKOUT_SCRIPT = (
    "import os, subprocess, sys; "
    "expected = os.environ.get('CODEFURY_EXPECTED_SHA', '').strip().lower(); "
    "completed = subprocess.run(['git', '-C', '/workspace', 'rev-parse', 'HEAD'], "
    "capture_output=True, text=True); "
    "actual = completed.stdout.strip().lower(); "
    "sys.exit(0 if actual and actual == expected else 1)"
)


def _sanitize_dns1123(value: str) -> str:
    replaced = _DNS_INVALID_RE.sub("-", value.lower())
    collapsed = _DNS_HYPHEN_RUN_RE.sub("-", replaced)
    return collapsed.strip("-")[:_DNS1123_MAX_LENGTH].rstrip("-")


def job_name_for(service_id: str | None, execution_component: str) -> str:
    if service_id and len(service_id) > 12:
        digest = hashlib.sha256(service_id.encode("utf-8")).hexdigest()[:8]
        raw = f"cf-{service_id[:12]}-{digest}-{execution_component}"
    elif service_id:
        raw = f"cf-{service_id[:12]}-{execution_component}"
    else:
        raw = f"cf-{execution_component}"
    candidate = _sanitize_dns1123(raw)
    if candidate != raw:
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
        candidate = f"{candidate[:54].rstrip('-')}-{digest}"
    return candidate


def pvc_name_for(job_name: str) -> str:
    return _sanitize_dns1123(f"{job_name}-ws")


def safe_label_value(value: str) -> str:
    if len(value) <= _DNS1123_MAX_LENGTH and _LABEL_VALUE_RE.fullmatch(value):
        return value
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:56]
    return f"sha256-{digest}"



def build_helper_pod_manifest(
    *,
    name: str,
    namespace: str,
    image: str,
    pull_policy: str,
    worker_uid: int,
    labels: dict[str, str],
    pvc_name: str,
    mount_path: str,
    sub_path: str | None = None,
    read_only: bool = False,
) -> dict[str, Any]:
    """Build a hardened helper pod manifest mounting the workspace PVC."""
    volume_mount: dict[str, Any] = {
        "name": "workspace",
        "mountPath": mount_path,
    }
    if sub_path is not None:
        volume_mount["subPath"] = sub_path
    if read_only:
        volume_mount["readOnly"] = True
    pod_sc = pod_security_context(worker_uid)
    container_sc = container_security_context(worker_uid)
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": name,
            "namespace": namespace,
            "labels": dict(labels),
        },
        "spec": {
            "serviceAccountName": "codefury-worker",
            "restartPolicy": "Never",
            "automountServiceAccountToken": False,
            "securityContext": pod_sc,
            "containers": [
                {
                    "name": "helper",
                    "image": image,
                    "imagePullPolicy": pull_policy,
                    "securityContext": container_sc,
                    "volumeMounts": [volume_mount],
                }
            ],
            "volumes": [
                {
                    "name": "workspace",
                    "persistentVolumeClaim": {"claimName": pvc_name},
                }
            ],
        },
    }



def canonicalize_quantities(spec: dict[str, Any]) -> dict[str, Any]:
    """Rewrite resource quantities to the form the apiserver stores."""
    for field in ("containers", "initContainers"):
        for container in spec.get(field) or []:
            resources = container.get("resources") or {}
            for section in ("requests", "limits"):
                values = resources.get(section) or {}
                if "cpu" in values:
                    milli = parse_cpu_millicores(str(values["cpu"]))
                    values["cpu"] = (
                        str(milli // 1000) if milli % 1000 == 0 else f"{milli}m"
                    )
                for key in ("memory", "ephemeral-storage"):
                    if key in values:
                        values[key] = str(parse_memory_bytes(str(values[key])))
    return spec

def spec_hash(pod_spec: Mapping[str, Any]) -> str:
    canonical = json.dumps(pod_spec, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_pvc_manifest(
    *,
    name: str,
    namespace: str,
    storage_class: str | None,
    size: str,
    labels: Mapping[str, str],
    annotations: Mapping[str, str],
) -> dict[str, Any]:
    spec: dict[str, Any] = {"accessModes": ["ReadWriteOnce"]}
    if storage_class:
        spec["storageClassName"] = storage_class
    spec["resources"] = {"requests": {"storage": size}}
    return {
        "apiVersion": "v1",
        "kind": KIND_PVC,
        "metadata": {
            "name": name,
            "namespace": namespace,
            "labels": dict(labels),
            "annotations": dict(annotations),
        },
        "spec": spec,
    }


def pod_security_context(worker_uid: int) -> dict[str, Any]:
    return {
        "runAsNonRoot": True,
        "runAsUser": worker_uid,
        "fsGroup": worker_uid,
        "seccompProfile": {"type": "RuntimeDefault"},
    }


def container_security_context(worker_uid: int) -> dict[str, Any]:
    return {
        "allowPrivilegeEscalation": False,
        "capabilities": {"drop": ["ALL"]},
        "readOnlyRootFilesystem": True,
        "runAsNonRoot": True,
        "runAsUser": worker_uid,
    }


def _build_resources(
    *,
    cpu_request: str,
    cpu_limit: str,
    memory_request: str,
    memory_limit: str,
    ephemeral_storage: str | None,
) -> dict[str, Any]:
    requests: dict[str, Any] = {"cpu": cpu_request, "memory": memory_request}
    limits: dict[str, Any] = {"cpu": cpu_limit, "memory": memory_limit}
    if ephemeral_storage:
        requests["ephemeral-storage"] = ephemeral_storage
        limits["ephemeral-storage"] = ephemeral_storage
    return {"requests": requests, "limits": limits}


def build_job_manifest(
    *,
    name: str,
    namespace: str,
    image: str,
    pull_policy: str,
    pvc_name: str,
    labels: Mapping[str, str],
    annotations: Mapping[str, str],
    active_deadline_s: int,
    termination_grace_s: int,
    cpu_request: str,
    cpu_limit: str,
    memory_request: str,
    memory_limit: str,
    ephemeral_storage: str | None,
    worker_uid: int = DEFAULT_WORKER_UID,
    base_sha: str,
    service_account_name: str = "codefury-worker",
) -> dict[str, Any]:
    resource_kwargs = {
        "cpu_request": cpu_request,
        "cpu_limit": cpu_limit,
        "memory_request": memory_request,
        "memory_limit": memory_limit,
        "ephemeral_storage": ephemeral_storage,
    }
    init_container = {
        "name": "verify-checkout",
        "image": image,
        "imagePullPolicy": pull_policy,
        "command": ["python", "-c", _VERIFY_CHECKOUT_SCRIPT],
        "env": [
            {"name": "CODEFURY_EXPECTED_SHA", "value": base_sha},
            {"name": "BASE_SHA", "value": base_sha},
        ],
        "securityContext": container_security_context(worker_uid),
        "resources": _build_resources(**resource_kwargs),
        "volumeMounts": [
            {"name": "workspace", "mountPath": "/workspace", "subPath": "repo"}
        ],
    }
    worker_container = {
        "name": "worker",
        "image": image,
        "imagePullPolicy": pull_policy,
        "resources": _build_resources(**resource_kwargs),
        "securityContext": container_security_context(worker_uid),
        "volumeMounts": [
            {"name": "workspace", "mountPath": "/workspace", "subPath": "repo"},
            {"name": "workspace", "mountPath": "/tmp", "subPath": "output"},
            {
                "name": "workspace",
                "mountPath": "/codefury-input",
                "subPath": "input",
                "readOnly": True,
            },
        ],
    }
    pod_spec: dict[str, Any] = {
        "serviceAccountName": service_account_name,
        "terminationGracePeriodSeconds": termination_grace_s,
        "restartPolicy": "Never",
        "automountServiceAccountToken": False,
        "securityContext": pod_security_context(worker_uid),
        "initContainers": [init_container],
        "containers": [worker_container],
        "volumes": [
            {
                "name": "workspace",
                "persistentVolumeClaim": {"claimName": pvc_name},
            }
        ],
    }
    canonicalize_quantities(pod_spec)
    job_annotations = dict(annotations)
    job_annotations[ANNOTATION_SPEC_HASH] = spec_hash(pod_spec)
    return {
        "apiVersion": "batch/v1",
        "kind": KIND_JOB,
        "metadata": {
            "name": name,
            "namespace": namespace,
            "labels": dict(labels),
            "annotations": job_annotations,
        },
        "spec": {
            "completions": 1,
            "parallelism": 1,
            "backoffLimit": 0,
            "activeDeadlineSeconds": active_deadline_s,
            "template": {
                "metadata": {"labels": dict(labels)},
                "spec": pod_spec,
            },
        },
    }




def effective_resource_limits(
    *,
    cpu_request: str,
    cpu_limit: str,
    memory_request: str,
    memory_limit: str,
    cpu_millicores: int | None,
    memory_bytes: int | None,
) -> tuple[str, str, str, str]:
    """Clamp configured requests/limits by per-request resources, then
    clamp requests to the effective limits (apiserver rejects request>limit)."""
    cpu_limit_m = parse_cpu_millicores(cpu_limit)
    cpu_request_m = parse_cpu_millicores(cpu_request)
    memory_limit_b = parse_memory_bytes(memory_limit)
    memory_request_b = parse_memory_bytes(memory_request)
    if cpu_millicores is not None:
        cpu_limit_m = min(cpu_limit_m, cpu_millicores)
    if memory_bytes is not None:
        memory_limit_b = min(memory_limit_b, memory_bytes)
    cpu_request_m = min(cpu_request_m, cpu_limit_m)
    memory_request_b = min(memory_request_b, memory_limit_b)
    return (
        f"{cpu_request_m}m",
        f"{cpu_limit_m}m",
        str(memory_request_b),
        str(memory_limit_b),
    )
