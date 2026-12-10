"""Stage a repository bundle onto a PVC and collect results from it."""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from orchestrator.execution.kubernetes_artifacts import find_result
from orchestrator.execution.kubernetes_client import (
    KubectlClient,
    KubernetesError,
    KubernetesTimeoutError,
    decode_output,
)
from orchestrator.execution.kubernetes_job import KubernetesJobManager
from orchestrator.execution.kubernetes_manifests import (
    container_security_context,
    pod_security_context,
)

logger = logging.getLogger(__name__)

_DATA_DIR = "/codefury-data"
_INPUT_DIR = "/codefury-data/input"
_REPO_DIR = "/codefury-data/repo"
_OUTPUT_DIR = "/codefury-data/output"
_BUNDLE_REMOTE_PATH = "/codefury-data/input/base.bundle"
_COLLECT_MOUNT_PATH = "/codefury-out"
_POLL_INTERVAL_S = 0.5
_POD_RUNNING_TIMEOUT_S = 120.0
_POD_GONE_TIMEOUT_S = 60.0
_WORKER_GIT_NAME = "CodeFury Worker"
_WORKER_GIT_EMAIL = "worker@codefury.invalid"
_STDERR_TAIL_CHARS = 2000


@dataclass(frozen=True)
class WorkspaceConfig:
    """Kubernetes worker image and PVC provisioning settings."""

    image: str
    pull_policy: str = "IfNotPresent"
    storage_class: str | None = None
    size: str = "1Gi"
    worker_uid: int = 10001

    def __post_init__(self) -> None:
        if not self.image or not self.image.strip():
            raise ValueError("kubernetes worker image is required")
        if not self.pull_policy or not self.pull_policy.strip():
            raise ValueError("kubernetes image pull policy is required")
        if self.storage_class is None or not self.storage_class.strip():
            raise ValueError(
                "kubernetes storage_class is required: PVC provisioning "
                "needs an explicit storage class"
            )
        if not self.size or not self.size.strip():
            raise ValueError("kubernetes PVC size is required")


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


def _bundle_source_ref(list_heads_output: str, base_sha: str) -> str:
    """Find the bundle ref advertising ``base_sha`` (bundles have no HEAD)."""
    for line in list_heads_output.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].lower() == base_sha.lower():
            return parts[1]
    raise KubernetesError(
        f"base bundle does not advertise base SHA {base_sha!r}"
    )


def _pod_status_message(pod: dict[str, Any]) -> str:
    status = pod.get("status") or {}
    parts: list[str] = []
    phase = status.get("phase")
    if phase:
        parts.append(f"phase={phase}")
    if status.get("message"):
        parts.append(str(status["message"]))
    for container_status in status.get("containerStatuses") or []:
        state = container_status.get("state") or {}
        for state_name in ("terminated", "waiting"):
            inner = state.get(state_name) or {}
            if inner.get("message"):
                parts.append(str(inner["message"]))
            elif inner.get("reason"):
                parts.append(str(inner["reason"]))
    return "; ".join(parts) if parts else "unknown pod status"


class KubernetesWorkspaceManager:
    """Stage bundles onto job PVCs and collect outputs via helper pods."""

    def __init__(
        self,
        client: KubectlClient,
        job_manager: KubernetesJobManager,
        config: WorkspaceConfig,
        *,
        namespace: str,
    ) -> None:
        self._client = client
        self._job_manager = job_manager
        self._config = config
        self._namespace = namespace
        self._storage_class_validated = False

    @property
    def client(self) -> KubectlClient:
        return self._client

    @property
    def job_manager(self) -> KubernetesJobManager:
        return self._job_manager

    @property
    def config(self) -> WorkspaceConfig:
        return self._config

    @property
    def namespace(self) -> str:
        return self._namespace

    def stage(
        self,
        *,
        job_name: str,
        pvc_name: str,
        labels: dict[str, str],
        annotations: dict[str, str],
        bundle_path: Path,
        base_sha: str,
    ) -> dict[str, Any]:
        """Ensure the PVC and clone ``base_sha`` from ``bundle_path`` onto it."""
        if not self._storage_class_validated:
            if self._client.get("storageclass", self._config.storage_class or "") is None:
                raise KubernetesError(
                    f"Kubernetes StorageClass {self._config.storage_class!r} does not "
                    "exist in this cluster; configure an existing ReadWriteOnce "
                    "StorageClass (kind's default is named 'standard')"
                )
            self._storage_class_validated = True
        pvc_manifest = self._job_manager.build_pvc_manifest(
            name=pvc_name,
            namespace=self._namespace,
            storage_class=self._config.storage_class,
            size=self._config.size,
            labels=labels,
            annotations=annotations,
        )
        pvc = self._job_manager.ensure_pvc(pvc_manifest)
        pod_name = f"{job_name}-stage"
        manifest = build_helper_pod_manifest(
            name=pod_name,
            namespace=self._namespace,
            image=self._config.image,
            pull_policy=self._config.pull_policy,
            worker_uid=self._config.worker_uid,
            labels={**labels, "io.codefury.helper": "stage"},
            pvc_name=pvc_name,
            mount_path=_DATA_DIR,
        )
        self._client.apply(manifest)
        staged_ok = False
        try:
            self.wait_pod_running(pod_name, timeout_s=_POD_RUNNING_TIMEOUT_S)
            self._exec_checked(
                pod_name,
                ["mkdir", "-p", _INPUT_DIR, _REPO_DIR, _OUTPUT_DIR],
            )
            self._exec_checked(
                pod_name,
                [
                    "python",
                    "-c",
                    "import shutil; from pathlib import Path; "
                    f"shutil.rmtree({_OUTPUT_DIR!r}, ignore_errors=True); "
                    f"Path({_OUTPUT_DIR!r}).mkdir(parents=True, exist_ok=True)",
                ],
            )
            self._client.cp_to_pod(pod_name, bundle_path, _BUNDLE_REMOTE_PATH)
            heads = self._exec_checked(
                pod_name, ["git", "bundle", "list-heads", _BUNDLE_REMOTE_PATH]
            )
            source_ref = _bundle_source_ref(decode_output(heads.stdout), base_sha)
            self._exec_checked(
                pod_name, ["git", "init", "--quiet", _REPO_DIR]
            )
            self._exec_checked(
                pod_name,
                [
                    "git",
                    "-C",
                    _REPO_DIR,
                    "fetch",
                    "--quiet",
                    "--no-tags",
                    _BUNDLE_REMOTE_PATH,
                    f"{source_ref}:refs/codefury/base",
                ],
            )
            self._exec_checked(
                pod_name,
                ["git", "-C", _REPO_DIR, "checkout", "--detach", base_sha],
            )
            self._exec_checked(
                pod_name,
                ["git", "-C", _REPO_DIR, "config", "user.name", _WORKER_GIT_NAME],
            )
            self._exec_checked(
                pod_name,
                ["git", "-C", _REPO_DIR, "config", "user.email", _WORKER_GIT_EMAIL],
            )
            result = self._exec_checked(
                pod_name, ["git", "-C", _REPO_DIR, "rev-parse", "HEAD"]
            )
            head = decode_output(result.stdout).strip().lower()
            if head != base_sha.lower():
                raise KubernetesError(
                    f"staged repo HEAD {head!r} does not match base SHA "
                    f"{base_sha.lower()!r}"
                )
            staged_ok = True
        finally:
            try:
                self._delete_pod(pod_name)
            except Exception:
                if staged_ok:
                    raise
                logger.exception(
                    "failed to delete staging pod %s after staging failure",
                    pod_name,
                )
        return pvc

    def collect(
        self,
        *,
        job_name: str,
        pvc_name: str,
        labels: dict[str, str],
        dest_dir: Path,
    ) -> Path:
        """Copy the PVC ``output`` subtree into ``dest_dir`` via a helper pod.

        Raises :class:`KubernetesError` if copying succeeded but the
        collector pod could not be confirmed deleted; the caller then
        keeps cleanup responsibility for that pod.
        """
        pod_name = f"{job_name}-collect"
        manifest = build_helper_pod_manifest(
            name=pod_name,
            namespace=self._namespace,
            image=self._config.image,
            pull_policy=self._config.pull_policy,
            worker_uid=self._config.worker_uid,
            labels={**labels, "io.codefury.helper": "collect"},
            pvc_name=pvc_name,
            mount_path=_COLLECT_MOUNT_PATH,
            sub_path="output",
            read_only=True,
        )
        self._client.apply(manifest)
        collected_dir: Path | None = None
        collected_ok = False
        try:
            self.wait_pod_running(pod_name, timeout_s=_POD_RUNNING_TIMEOUT_S)
            dest_dir.mkdir(parents=True, exist_ok=True)
            self._client.cp_from_pod(pod_name, _COLLECT_MOUNT_PATH, dest_dir / "output")
            collected_dir = self._find_output_dir(dest_dir)
            collected_ok = True
        finally:
            try:
                self._delete_pod(pod_name)
            except Exception:
                if collected_ok:
                    raise
                logger.exception(
                    "failed to delete collector pod %s after collection failure",
                    pod_name,
                )
        return collected_dir

    def wait_pod_running(
        self, pod_name: str, *, timeout_s: float = 120.0
    ) -> dict[str, Any]:
        """Wait server-side until the pod is Ready; raise on Failed/timeout."""
        try:
            self._client.wait("pod", pod_name, "Ready", timeout_s=timeout_s)
        except KubernetesError:
            pod = self._client.get("pod", pod_name)
            if pod is not None and str((pod.get("status") or {}).get("phase") or "") in {
                "Failed",
                "Succeeded",
            }:
                raise KubernetesError(
                    f"pod {pod_name} did not reach Running: "
                    f"{_pod_status_message(pod)}"
                ) from None
            raise KubernetesTimeoutError(
                f"timed out after {timeout_s}s waiting for pod {pod_name} to run"
            ) from None
        pod = self._client.get("pod", pod_name)
        return pod or {}

    def wait_pod_gone(self, pod_name: str, *, timeout_s: float = 60.0) -> None:
        """Wait server-side until the pod no longer exists."""
        try:
            self._client.wait("pod", pod_name, "delete", timeout_s=timeout_s)
        except KubernetesError:
            if self._client.get("pod", pod_name) is not None:
                raise KubernetesTimeoutError(
                    f"timed out after {timeout_s}s waiting for pod "
                    f"{pod_name} to be deleted"
                ) from None

    def _delete_pod(self, pod_name: str) -> None:
        self._client.delete("pod", pod_name)
        self.wait_pod_gone(pod_name, timeout_s=_POD_GONE_TIMEOUT_S)

    def _exec_checked(
        self, pod_name: str, argv: list[str]
    ) -> subprocess.CompletedProcess[bytes]:
        result = self._client.exec(pod_name, argv)
        if result.returncode != 0:
            detail = decode_output(result.stderr).strip()[-_STDERR_TAIL_CHARS:]
            if not detail:
                detail = decode_output(result.stdout).strip()[-_STDERR_TAIL_CHARS:]
            raise KubernetesError(
                f"exec {' '.join(argv[:2])} failed in pod {pod_name} "
                f"(exit {result.returncode}): {detail}"
            )
        return result

    @staticmethod
    def _find_output_dir(dest_dir: Path) -> Path:
        return find_result(dest_dir).parent
