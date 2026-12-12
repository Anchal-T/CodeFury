"""In-memory kubectl fake shared by the Kubernetes unit suites."""

from __future__ import annotations

import copy
import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from orchestrator.execution.kubernetes_client import (
    KubectlClient,
    KubernetesError,
    OwnershipConflictError,
)

TRANSFER_SHA = "0123456789abcdef0123456789abcdef01234567"
SUPERVISOR_ARGV = ["python", "/opt/codefury/worker_runtime.py", "/tmp/codefury-request.json"]


def _normalize(kind: str) -> str:
    lower = kind.lower()
    if lower == "persistentvolumeclaim":
        return "PersistentVolumeClaim"
    if lower == "storageclass":
        return "Storageclass"
    return kind.capitalize()


class FakeClient(KubectlClient):
    """In-memory object store behind the client's get/apply/list/delete API.

    Applying a Job cascade-creates its Running worker Pod, mirroring the
    real scheduler. ``cp_from_pod`` materializes result/bundle files from
    the scripted payload so runtime collection can be exercised offline.
    """

    def __init__(self) -> None:
        super().__init__(context="test-context", namespace="test-ns")
        self.objects: dict[tuple[str, str], dict[str, Any]] = {}
        self.applied: list[dict[str, Any]] = []
        self.deleted_calls: list[tuple[str, str, str | None]] = []
        self.exec_calls: list[tuple[str, list[str], bytes | None, float | None]] = []
        self.exec_overrides: dict[tuple[str, ...], subprocess.CompletedProcess[bytes]] = {}
        self.exec_errors: dict[tuple[str, ...], Exception] = {}
        self.cp_to_calls: list[tuple[str, Path, str]] = []
        self.cp_from_calls: list[tuple[str, str, Path]] = []
        self.delete_failures: set[tuple[str, str]] = set()
        self.result_payload: dict[str, Any] = {
            "worker": {
                "returncode": 0,
                "stdout": "worker ok",
                "stderr": "",
                "timed_out": False,
                "duration_s": 0.25,
            },
            "tests": {
                "passed": True,
                "output": "1 passed",
                "timed_out": False,
                "returncode": 0,
            },
            "transfer_sha": TRANSFER_SHA,
            "blocked_marker": False,
        }
        self.omit_result = False
        self.omit_bundle = False
        self._uid_counter = 0

    def get(self, kind: str, name: str) -> dict[str, Any] | None:
        stored = self.objects.get((_normalize(kind), name))
        return copy.deepcopy(stored) if stored is not None else None

    def list(self, kind: str, *, selector: str | None = None) -> list[dict[str, Any]]:
        pairs = (
            dict(part.split("=", 1) for part in selector.split(",") if "=" in part)
            if selector
            else {}
        )
        normalized = _normalize(kind)
        return [
            copy.deepcopy(obj)
            for (stored_kind, _name), obj in self.objects.items()
            if stored_kind == normalized
            and all(
                ((obj.get("metadata") or {}).get("labels") or {}).get(k) == v
                for k, v in pairs.items()
            )
        ]

    def apply(self, manifest: Mapping[str, Any]) -> subprocess.CompletedProcess[bytes]:
        snapshot = copy.deepcopy(dict(manifest))
        metadata = snapshot.setdefault("metadata", {})
        normalized = _normalize(str(snapshot["kind"]))
        name = str(metadata["name"])
        if not metadata.get("uid"):
            self._uid_counter += 1
            metadata["uid"] = f"uid-{name}"
        self.objects[(normalized, name)] = snapshot
        self.applied.append(snapshot)
        if normalized == "Job":
            pod_name = f"{name}-worker"
            labels = {**(metadata.get("labels") or {}), "job-name": name}
            self.objects[("Pod", pod_name)] = {
                "apiVersion": "v1",
                "kind": "Pod",
                "metadata": {
                    "name": pod_name,
                    "namespace": "test-ns",
                    "uid": f"uid-{pod_name}",
                    "labels": labels,
                    "ownerReferences": [{
                        "kind": "Job", "name": name, "uid": metadata["uid"], "controller": True,
                    }],
                },
                "spec": {"nodeName": "node-1"},
                "status": {"phase": "Running", "podIP": "10.0.0.9"},
            }
        return subprocess.CompletedProcess(
            ["apply"], 0, json.dumps(snapshot).encode("utf-8"), b""
        )

    def delete(
        self,
        kind: str,
        name: str,
        *,
        uid: str | None = None,
        grace_period_s: int | None = None,
    ) -> bool:
        del grace_period_s
        normalized = _normalize(kind)
        self.deleted_calls.append((normalized, name, uid))
        if (normalized, name) in self.delete_failures:
            raise KubernetesError("injected delete failure")
        existing = self.objects.get((normalized, name))
        if existing is None:
            return False
        if uid:
            actual = str((existing.get("metadata") or {}).get("uid") or "")
            if actual != uid:
                raise OwnershipConflictError(f"{kind} {name} UID mismatch")
        del self.objects[(normalized, name)]
        if normalized == "Job":
            pod_keys = [
                key
                for key, obj in self.objects.items()
                if key[0] == "Pod"
                and ((obj.get("metadata") or {}).get("labels") or {}).get("job-name")
                == name
            ]
            for key in pod_keys:
                del self.objects[key]
        return True

    def exec(
        self,
        pod: str,
        argv: Sequence[str],
        *,
        container: str | None = None,
        input_bytes: bytes | None = None,
        input_file: Path | None = None,
        timeout_s: float | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        del container
        if input_file is not None:
            input_bytes = input_file.read_bytes()
        argv_list = list(argv)
        self.exec_calls.append((pod, argv_list, input_bytes, timeout_s))
        error = self.exec_errors.get(tuple(argv_list))
        if error is not None:
            raise error
        override = self.exec_overrides.get(tuple(argv_list))
        if override is not None:
            return override
        return subprocess.CompletedProcess(argv_list, 0, b"", b"")

    def cp_to_pod(
        self,
        pod: str,
        local_path: Path,
        remote_path: str,
        *,
        timeout_s: float | None = None,
    ) -> None:
        del timeout_s
        self.cp_to_calls.append((pod, local_path, remote_path))

    def cp_from_pod(
        self,
        pod: str,
        remote_path: str,
        local_path: Path,
        *,
        timeout_s: float | None = None,
    ) -> None:
        del timeout_s
        self.cp_from_calls.append((pod, remote_path, local_path))
        local_path.parent.mkdir(parents=True, exist_ok=True)
        if remote_path.endswith("codefury-result.json"):
            if self.omit_result:
                raise KubernetesError(f"no such file: {remote_path}")
            local_path.write_text(json.dumps(self.result_payload), encoding="utf-8")
        elif remote_path.endswith("codefury-result.bundle"):
            if self.omit_bundle:
                raise KubernetesError(f"no such file: {remote_path}")
            local_path.write_bytes(b"fake-transfer-bundle")
        else:
            local_path.write_bytes(b"cp-from-payload")
