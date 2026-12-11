"""Startup reconciliation and session lifecycle for Kubernetes executions.

Discovers Jobs owned by this Worker Service, verifies them against
durable execution records (labels + UID), and deletes only verified
Jobs. Anything unverifiable is reported as a cleanup error so the
record stays cleanup-pending and fenced from retry. Also owns the
shared pod-wait helpers and the verified teardown/pinning of live
sessions that the runtime delegates to.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from orchestrator.execution.kubernetes_client import (
    KubectlClient,
    KubernetesError,
    KubernetesTimeoutError,
    OwnershipConflictError,
)
from orchestrator.execution.kubernetes_job import KubernetesJobManager
from orchestrator.execution.kubernetes_session import KubernetesSession
from orchestrator.execution.kubernetes_manifests import (
    job_name_for,
    safe_label_value,
)
from orchestrator.execution.runtime import RuntimeReconciliation

logger = logging.getLogger(__name__)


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
    """Reconcile durable execution records against cluster Jobs."""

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
        for job_name, job in jobs_by_name.items():
            labels = (job.get("metadata") or {}).get("labels") or {}
            owner = str(labels.get("io.codefury.execution_id") or "")
            if not job_name or (owner and owner in record_ids):
                continue
            try:
                verify_owned_labels(job, service_id=service_id, execution_id=owner)
                orphan_uid = self._jobs.job_uid(job)
                if not orphan_uid:
                    raise OwnershipConflictError(
                        f"Job {job_name} has no UID to verify before deletion"
                    )
                self._jobs.delete_job(job_name, uid=orphan_uid)
                self.wait_pods_gone(job_name)
            except Exception as exc:
                errors[owner or job_name] = str(exc)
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
        job = jobs_by_name.get(job_name) or self._jobs.get_job(job_name)
        if job is None:
            self._delete_owned_pods(job_name, service_id, execution_id)
            return
        verify_owned_labels(job, service_id=service_id, execution_id=execution_id)
        job_uid = self._jobs.job_uid(job)
        if container_uid and job_uid != container_uid:
            raise OwnershipConflictError(
                f"Job {job_name} UID {job_uid} does not match durable "
                f"record UID {container_uid}"
            )
        effective_uid = job_uid or container_uid
        if not effective_uid:
            raise OwnershipConflictError(
                f"Job {job_name} has no UID to verify before deletion"
            )
        self._jobs.delete_job(job_name, uid=effective_uid)
        self.wait_pods_gone(job_name)

    def _delete_owned_pods(
        self, job_name: str, service_id: str, execution_id: str
    ) -> None:
        """Delete verified Pods of a missing Job and confirm they are gone."""
        for pod in self._jobs.list_job_pods(job_name):
            verify_owned_labels(pod, service_id=service_id, execution_id=execution_id)
            metadata = pod.get("metadata") or {}
            name = str(metadata.get("name") or "")
            uid = str(metadata.get("uid") or "")
            if not name or not uid:
                raise OwnershipConflictError(
                    f"Pod of missing Job {job_name} cannot be UID-verified"
                )
            self._client.delete("pod", name, uid=uid)
        self.wait_pods_gone(job_name)

    @staticmethod
    def _record_job_name(execution: object, service_id: str) -> str:
        container_name = str(getattr(execution, "container_name", "") or "")
        if "/" in container_name:
            return container_name.rsplit("/", 1)[-1]
        if container_name:
            return container_name
        return job_name_for(service_id, str(getattr(execution, "execution_id")))

    def pin_worker_pod(self, session: KubernetesSession) -> str:
        """Return the prepared Pod only if its UID still matches the pin."""
        if not session.pod_name:
            name = self._recovery.fresh_worker_pod(session.job_name)
            session.pod_name = name
            obj = self._client.get("pod", name)
            session.pod_uid = str((obj or {}).get("metadata", {}).get("uid") or "")
            return name
        pod = self._client.get("pod", session.pod_name)
        if pod is None:
            raise KubernetesError(
                f"pinned worker Pod {session.pod_name} disappeared before completion"
            )
        uid = str((pod.get("metadata") or {}).get("uid") or "")
        if session.pod_uid and uid != session.pod_uid:
            raise KubernetesError(
                f"worker Pod {session.pod_name} identity changed "
                f"(UID {uid} != pinned {session.pod_uid}); refusing to "
                "execute or collect from a replacement Pod"
            )
        if not session.pod_uid:
            session.pod_uid = uid
        phase = str((pod.get("status") or {}).get("phase") or "")
        if phase != "Running":
            raise KubernetesError(
                f"pinned worker Pod {session.pod_name} is not Running (phase={phase or 'unknown'})"
            )
        return session.pod_name

    def terminate_session(self, session: KubernetesSession) -> None:
        job = self._jobs.get_job(session.job_name)
        if job is not None:
            verify_owned_labels(
                job, service_id=session.service_id, execution_id=session.execution_id
            )
            uid = self._jobs.job_uid(job) or session.job_uid
            if not uid:
                raise OwnershipConflictError(
                    f"Job {session.job_name} has no UID to verify before deletion"
                )
            self._jobs.delete_job(session.job_name, uid=uid)
            session.job_uid = uid
        self.wait_pods_gone(session.job_name)

    def cleanup_session(self, session: KubernetesSession) -> None:
        try:
            self.terminate_session(session)
        except Exception as exc:
            raise KubernetesError(
                f"Kubernetes cleanup incomplete for {session.job_name}: {exc}"
            ) from exc
        session.temp_dir.cleanup()
        session.cleaned = True

    def cleanup_failed_prepare(
        self,
        session: KubernetesSession | None,
        job_name: str,
        service_id: str | None,
        execution_component: str,
        on_cleanup_failed: Callable[[], None] | None,
    ) -> None:
        try:
            if session is not None:
                self.cleanup_session(session)
                return
            job = self._jobs.get_job(job_name)
            if job is not None:
                if service_id is None:
                    raise OwnershipConflictError(
                        "cannot verify ownership of partially prepared Job "
                        "without service_id"
                    )
                verify_owned_labels(
                    job, service_id=service_id, execution_id=execution_component
                )
                failed_uid = self._jobs.job_uid(job)
                if not failed_uid:
                    raise OwnershipConflictError(
                        f"Job {job_name} has no UID to verify before deletion"
                    )
                self._jobs.delete_job(job_name, uid=failed_uid)
                self.wait_pods_gone(job_name)
        except Exception:
            logger.exception("failed to clean up partially prepared Kubernetes Job")
            if on_cleanup_failed is not None:
                on_cleanup_failed()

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

    def wait_pods_gone(self, job_name: str) -> None:
        deadline = time.monotonic() + 60.0
        interval = self._poll_interval_s
        while time.monotonic() < deadline:
            if not self._jobs.list_job_pods(job_name):
                return
            time.sleep(interval)
            interval = min(interval * 2, 5.0)
        raise KubernetesTimeoutError(f"Pods for Job {job_name} did not terminate")
