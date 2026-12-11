"""Startup reconciliation for Kubernetes-owned execution resources.

Discovers Jobs, helper Pods, and PVCs owned by this Worker Service,
verifies them against durable execution records (labels + UID), and
deletes only verified resources. Anything unverifiable is reported as a
cleanup error so the record stays cleanup-pending and fenced from retry.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

from orchestrator.execution.kubernetes_client import (
    KubectlClient,
    KubernetesError,
    KubernetesTimeoutError,
    OwnershipConflictError,
)
from orchestrator.execution.kubernetes_job import KubernetesJobManager
from orchestrator.execution.kubernetes_manifests import (
    KIND_PVC,
    job_name_for,
    pvc_name_for,
    safe_label_value,
)
from orchestrator.execution.runtime import RuntimeReconciliation


def verify_owned_labels(
    obj: Mapping[str, Any], *, service_id: str | None, execution_id: str
) -> None:
    """Raise OwnershipConflictError unless labels prove this execution's."""
    metadata = obj.get("metadata") or {}
    labels = metadata.get("labels") or {}
    if labels.get("io.codefury.managed") != "true" or (
        labels.get("io.codefury.runtime") not in (None, "kubernetes")
    ):
        raise OwnershipConflictError("object is not a managed Kubernetes execution")
    if service_id is not None and labels.get("io.codefury.service_id") != (
        safe_label_value(service_id)
    ):
        raise OwnershipConflictError("object service_id label does not match")
    if service_id is not None and labels.get("io.codefury.execution_id") != (
        safe_label_value(execution_id)
    ):
        raise OwnershipConflictError("object execution_id label does not match")
    if service_id is None and labels.get("io.codefury.execution_id") not in (
        None,
        safe_label_value(execution_id),
    ):
        raise OwnershipConflictError("object execution_id label does not match")


class KubernetesRecovery:
    """Reconcile durable execution records against cluster resources."""

    def __init__(
        self,
        jobs: KubernetesJobManager,
        client: KubectlClient,
        *,
        poll_interval_s: float = 1.0,
    ) -> None:
        self._jobs = jobs
        self._client = client
        self._poll_interval_s = max(0.1, poll_interval_s)

    def reconcile(
        self, executions: Sequence[object], *, service_id: str
    ) -> RuntimeReconciliation:
        cleaned: set[str] = set()
        errors: dict[str, str] = {}
        eligible: list[object] = []
        for execution in executions:
            execution_id = getattr(execution, "execution_id", None)
            runtime_kind = getattr(execution, "runtime_kind", None)
            state = getattr(execution, "state", None)
            cleanup_pending = bool(getattr(execution, "cleanup_pending", False))
            if runtime_kind != "kubernetes":
                if isinstance(execution_id, str) and (
                    state == "running"
                    or cleanup_pending
                    or getattr(execution, "container_id", None)
                    or getattr(execution, "container_name", None)
                ):
                    errors[execution_id] = (
                        "non-Kubernetes cleanup cannot be confirmed by "
                        "Kubernetes runtime"
                    )
                continue
            eligible.append(execution)
        owned_jobs = self._jobs.list_owned_jobs(service_id)
        jobs_by_name = {
            str((job.get("metadata") or {}).get("name") or ""): job for job in owned_jobs
        }
        record_ids = {
            str(getattr(execution, "execution_id"))
            for execution in eligible
            if getattr(execution, "execution_id", None) is not None
        }
        for execution in eligible:
            execution_id = str(getattr(execution, "execution_id"))
            try:
                self._reconcile_record(execution, service_id, jobs_by_name)
                cleaned.add(execution_id)
            except Exception as exc:
                errors[execution_id] = str(exc)
        self._sweep_orphans(service_id, record_ids, jobs_by_name, errors)
        return RuntimeReconciliation(frozenset(cleaned), errors)

    def _reconcile_record(
        self,
        execution: object,
        service_id: str,
        jobs_by_name: dict[str, dict[str, Any]],
    ) -> None:
        execution_id = str(getattr(execution, "execution_id"))
        job_name = self._record_job_name(execution, service_id)
        container_uid = str(getattr(execution, "container_id", "") or "")
        self._delete_helper_pods(service_id, execution_id)
        job = jobs_by_name.get(job_name) or self._jobs.get_job(job_name)
        if job is not None:
            verify_owned_labels(job, service_id=service_id, execution_id=execution_id)
            job_uid = self._jobs.job_uid(job)
            if container_uid and job_uid and job_uid != container_uid:
                raise OwnershipConflictError(
                    f"Job {job_name} UID {job_uid} does not match durable "
                    f"record UID {container_uid}"
                )
            self._jobs.delete_job(job_name, uid=job_uid or container_uid or None)
            self.wait_pods_gone(job_name)
        self._delete_owned_pvc(pvc_name_for(job_name), service_id, execution_id)

    def _sweep_orphans(
        self,
        service_id: str,
        record_ids: set[str],
        jobs_by_name: dict[str, dict[str, Any]],
        errors: dict[str, str],
    ) -> None:
        selector = (
            f"io.codefury.managed=true,"
            f"io.codefury.service_id={safe_label_value(service_id)}"
        )
        for job_name, job in jobs_by_name.items():
            labels = (job.get("metadata") or {}).get("labels") or {}
            owner = str(labels.get("io.codefury.execution_id") or "")
            if not job_name or (owner and owner in record_ids):
                continue
            key = owner or job_name
            try:
                verify_owned_labels(job, service_id=service_id, execution_id=owner)
                self._delete_helper_pods(service_id, owner)
                self._jobs.delete_job(job_name, uid=self._jobs.job_uid(job) or None)
                self.wait_pods_gone(job_name)
                self._delete_owned_pvc(
                    pvc_name_for(job_name), service_id, owner
                )
            except Exception as exc:
                errors[key] = str(exc)
        try:
            orphan_pvcs = self._client.list("persistentvolumeclaim", selector=selector)
            orphan_pods = self._client.list("pod", selector=selector)
        except KubernetesError as exc:
            errors["__orphan_sweep__"] = str(exc)
            return
        for pod in orphan_pods:
            metadata = pod.get("metadata") or {}
            labels = metadata.get("labels") or {}
            if "io.codefury.helper" not in labels:
                continue
            owner = str(labels.get("io.codefury.execution_id") or "")
            name = str(metadata.get("name") or "")
            if not name or (owner and owner in record_ids):
                continue
            try:
                verify_owned_labels(pod, service_id=service_id, execution_id=owner)
                self._client.delete("pod", name, uid=str(metadata.get("uid") or "") or None)
                self.wait_gone("pod", name)
            except Exception as exc:
                errors[owner or name] = str(exc)
        for pvc in orphan_pvcs:
            metadata = pvc.get("metadata") or {}
            labels = metadata.get("labels") or {}
            owner = str(labels.get("io.codefury.execution_id") or "")
            name = str(metadata.get("name") or "")
            if not name or (owner and owner in record_ids):
                continue
            try:
                verify_owned_labels(pvc, service_id=service_id, execution_id=owner)
                self._delete_owned_pvc(name, service_id, owner)
            except Exception as exc:
                errors[owner or name] = str(exc)

    def _delete_helper_pods(self, service_id: str, execution_id: str) -> None:
        selector = (
            f"io.codefury.managed=true,"
            f"io.codefury.service_id={safe_label_value(service_id)}"
        )
        for pod in self._client.list("pod", selector=selector):
            labels = (pod.get("metadata") or {}).get("labels") or {}
            if labels.get("io.codefury.execution_id") != safe_label_value(
                execution_id
            ):
                continue
            if "io.codefury.helper" not in labels:
                continue
            verify_owned_labels(pod, service_id=service_id, execution_id=execution_id)
            name = str((pod.get("metadata") or {}).get("name") or "")
            uid = str((pod.get("metadata") or {}).get("uid") or "")
            if name:
                self._client.delete("pod", name, uid=uid or None)
                self.wait_gone("pod", name)

    def _delete_owned_pvc(
        self, pvc_name: str, service_id: str, execution_id: str
    ) -> None:
        pvc = self._jobs.get_pvc(pvc_name)
        if pvc is None:
            return
        verify_owned_labels(pvc, service_id=service_id, execution_id=execution_id)
        uid = str((pvc.get("metadata") or {}).get("uid") or "")
        self._jobs.delete_pvc(pvc_name, uid=uid or None)
        self.wait_gone(KIND_PVC, pvc_name)

    @staticmethod
    def _record_job_name(execution: object, service_id: str) -> str:
        container_name = str(getattr(execution, "container_name", "") or "")
        if "/" in container_name:
            return container_name.rsplit("/", 1)[-1]
        if container_name:
            return container_name
        return job_name_for(service_id, str(getattr(execution, "execution_id")))

    def wait_pods_gone(self, job_name: str) -> None:
        deadline = time.monotonic() + 60.0
        interval = self._poll_interval_s
        while time.monotonic() < deadline:
            if not self._jobs.list_job_pods(job_name):
                return
            time.sleep(interval)
            interval = min(interval * 2, 5.0)
        raise KubernetesTimeoutError(f"Pods for Job {job_name} did not terminate")

    def wait_gone(self, kind: str, name: str) -> None:
        deadline = time.monotonic() + 60.0
        interval = self._poll_interval_s
        while time.monotonic() < deadline:
            if self._client.get(kind, name) is None:
                return
            time.sleep(interval)
            interval = min(interval * 2, 5.0)
        raise KubernetesTimeoutError(f"{kind} {name} did not disappear")


    def wait_for_worker_pod(self, job_name: str, *, timeout_s: float = 120.0) -> str:
        """Poll until the Job's worker Pod is Running; fail fast on Failed."""
        deadline = time.monotonic() + timeout_s
        interval = self._poll_interval_s
        while time.monotonic() < deadline:
            for pod in self._jobs.list_job_pods(job_name):
                phase = str((pod.get("status") or {}).get("phase") or "")
                name = str((pod.get("metadata") or {}).get("name") or "")
                if phase == "Running" and name:
                    return name
                if phase == "Failed":
                    raise KubernetesError(
                        f"Kubernetes worker Pod for {job_name} failed: "
                        f"{(pod.get('status') or {}).get('message', '')}"
                    )
            time.sleep(interval)
            interval = min(interval * 2, 5.0)
        raise KubernetesTimeoutError(
            f"Kubernetes worker Pod for {job_name} did not start in time"
        )

    def fresh_worker_pod(self, job_name: str) -> str:
        """Return the single Running worker Pod name, or raise."""
        running = [
            str((pod.get("metadata") or {}).get("name") or "")
            for pod in self._jobs.list_job_pods(job_name)
            if str((pod.get("status") or {}).get("phase") or "") == "Running"
        ]
        running = [name for name in running if name]
        if len(running) != 1:
            raise KubernetesError(
                f"expected exactly one Running worker Pod for {job_name}, "
                f"found {len(running)}"
            )
        return running[0]
