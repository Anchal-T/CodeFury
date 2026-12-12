"""Manifest builders and identity naming for Kubernetes executions."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any

from orchestrator.config_models import parse_cpu_millicores, parse_memory_bytes

LABEL_MANAGED = "io.codefury.managed"
LABEL_EXECUTION_ID = "io.codefury.execution_id"
LABEL_SERVICE_ID = "io.codefury.service_id"
ANNOTATION_SPEC_HASH = "io.codefury.spec-hash"

KIND_JOB = "Job"
KIND_POD = "Pod"

DEFAULT_WORKER_UID = 10001

WORKSPACE_DIR = "/workspace"
SCRATCH_DIR = "/tmp"
BUNDLE_REMOTE_PATH = "/tmp/base.bundle"

_DNS1123_MAX_LENGTH = 63
_LABEL_VALUE_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9\-._]*[A-Za-z0-9])?")
_DNS_INVALID_RE = re.compile(r"[^a-z0-9-]")
_DNS_HYPHEN_RUN_RE = re.compile(r"-+")

UNPACK_SCRIPT = """\
import subprocess, sys
bundle, sha, ws = sys.argv[1:4]
def run(*a):
    r = subprocess.run(["git", *a], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr.strip() or f"git {a[0]} failed")
    return r.stdout.strip()
if len(sha) not in (40, 64) or any(c not in "0123456789abcdefABCDEF" for c in sha):
    raise SystemExit("invalid base sha")
ref = None
for line in run("bundle", "list-heads", bundle).splitlines():
    parts = line.split()
    if len(parts) == 2 and parts[0].lower() == sha.lower():
        ref = parts[1]
        break
if ref is None:
    raise SystemExit("bundle does not advertise base sha")
fmt = ["--object-format=sha256"] if len(sha) == 64 else []
run("config", "--global", "--add", "safe.directory", ws)
run("init", "--quiet", *fmt, ws)
run("-C", ws, "fetch", "--quiet", "--no-tags", bundle, f"{ref}:refs/codefury/base")
run("-C", ws, "checkout", "--force", "--detach", sha)
run("-C", ws, "clean", "-fdx")
run("-C", ws, "config", "user.name", "CodeFury Worker")
run("-C", ws, "config", "user.email", "worker@codefury.invalid")
if run("-C", ws, "rev-parse", "HEAD").lower() != sha.lower():
    raise SystemExit("checked out HEAD does not match base sha")
"""

_FETCH_PROLOGUE = """\
import hashlib, sys, urllib.request
from pathlib import Path
cache_url, token_path, key, sha, bundle_path, workspace = sys.argv[1:7]
try:
    token = Path(token_path).read_text(encoding="utf-8").strip()
    Path(token_path).unlink(missing_ok=True)
    req = urllib.request.Request(
        f"{cache_url.rstrip('/')}/bundles/{key}/{sha}",
        headers={"Authorization": f"Bearer {token}"},
    )
    hasher = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=30) as resp:
        expected = resp.headers.get("X-Content-Sha256")
        if expected is None:
            sys.exit(2)
        with open(bundle_path, "wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                hasher.update(chunk)
                fh.write(chunk)
except SystemExit:
    raise
except Exception:
    sys.exit(2)
if hasher.hexdigest() != expected.strip().lower():
    sys.exit(2)
sys.argv = ["-", bundle_path, sha, workspace]
"""

FETCH_UNPACK_SCRIPT = _FETCH_PROLOGUE + f"exec({UNPACK_SCRIPT!r})\n"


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


def safe_label_value(value: str) -> str:
    if len(value) <= _DNS1123_MAX_LENGTH and _LABEL_VALUE_RE.fullmatch(value):
        return value
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:56]
    return f"sha256-{digest}"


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
    labels: Mapping[str, str],
    annotations: Mapping[str, str],
    active_deadline_s: int,
    termination_grace_s: int,
    cpu_request: str,
    cpu_limit: str,
    memory_request: str,
    memory_limit: str,
    ephemeral_storage: str | None,
    workspace_size: str,
    worker_uid: int = DEFAULT_WORKER_UID,
    service_account_name: str = "codefury-worker",
    runtime_class_name: str | None = None,
) -> dict[str, Any]:
    worker_container = {
        "name": "worker",
        "image": image,
        "imagePullPolicy": pull_policy,
        "command": ["python", "-c", "import time; time.sleep(10**8)"],
        "env": [{"name": "GIT_CONFIG_GLOBAL", "value": "/tmp/.gitconfig"}],
        "resources": _build_resources(
            cpu_request=cpu_request,
            cpu_limit=cpu_limit,
            memory_request=memory_request,
            memory_limit=memory_limit,
            ephemeral_storage=ephemeral_storage,
        ),
        "securityContext": container_security_context(worker_uid),
        "volumeMounts": [
            {"name": "workspace", "mountPath": WORKSPACE_DIR},
            {"name": "scratch", "mountPath": SCRATCH_DIR},
        ],
    }
    pod_spec: dict[str, Any] = {
        "serviceAccountName": service_account_name,
        "terminationGracePeriodSeconds": termination_grace_s,
        "restartPolicy": "Never",
        "automountServiceAccountToken": False,
        "securityContext": pod_security_context(worker_uid),
        "containers": [worker_container],
        "volumes": [
            {"name": "workspace", "emptyDir": {"sizeLimit": workspace_size}},
            {
                "name": "scratch",
                "emptyDir": {"sizeLimit": ephemeral_storage or workspace_size},
            },
        ],
    }
    if runtime_class_name:
        pod_spec["runtimeClassName"] = runtime_class_name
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
