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
from collections.abc import Callable, Sequence
from typing import Any

from orchestrator.execution.kubernetes_client import (
    KubectlClient,
    KubernetesError,
    KubernetesTimeoutError,
    OwnershipConflictError,
)
from orchestrator.execution.kubernetes_job import KubernetesJobManager
from orchestrator.execution.kubernetes_manifests import job_name_for, safe_label_value
from orchestrator.execution.kubernetes_observation import (
    ExecutionBinding,
    Observation,
    observe,
    verify_owned_labels,
)
from orchestrator.execution.kubernetes_session import KubernetesSession
from orchestrator.execution.runtime import RuntimeReconciliation

logger = logging.getLogger(__name__)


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
            safe_label_value(str(getattr(execution, "execution_id")))
            for execution in eligible
            if getattr(execution, "execution_id", None) is not None
        }
        for execution in eligible:
            execution_id = str(getattr(execution, "execution_id"))
            try:
                self.reconcile_record(execution, service_id, jobs_by_name)
                cleaned.add(execution_id)
            except Exception as exc:
                errors[execution_id] = str(exc)
        for job_name, job in jobs_by_name.items():
            labels = (job.get("metadata") or {}).get("labels") or {}
            owner = str(labels.get("io.codefury.execution_id") or "")
            if not job_name or (owner and owner in record_ids):
                continue
            try:
                if not owner or job_name != job_name_for(service_id, owner):
                    raise OwnershipConflictError("unverified orphan Job name")
                binding = ExecutionBinding(service_id, owner, self._jobs.job_uid(job))
                self._cleanup_binding(binding, jobs_by_name)
            except Exception as exc:
                errors[owner or job_name] = str(exc)
        return RuntimeReconciliation(frozenset(cleaned), errors)

    def _live_view(
        self,
        binding: ExecutionBinding,
        pods: list[dict],
        jobs_by_name: dict[str, dict] | None = None,
    ) -> Observation:
        if jobs_by_name is None:
            jobs_by_name = {
                job["metadata"]["name"]: job
                for job in self._jobs.list_owned_jobs(binding.service_id)
            }
        jobs = list(jobs_by_name.values())
        # A foreign or relabelled Job is invisible to the managed selector.
        if binding.name not in jobs_by_name:
            job = self._jobs.get_job(binding.name)
            if job:
                jobs.append(job)
        view = observe(binding, jobs, pods)
        view.require_consistent()
        return view

    def reconcile_record(
        self,
        execution: object,
        service_id: str,
        jobs_by_name: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        execution_id = str(getattr(execution, "execution_id"))
        uid = str(getattr(execution, "container_id", "") or "")
        binding = ExecutionBinding(service_id, execution_id, uid)
        stored = getattr(execution, "container_name", None)
        if stored and stored not in {binding.name, f"{self._client.namespace}/{binding.name}"}:
            raise OwnershipConflictError("durable Job namespace or name does not match execution")
        self._cleanup_binding(binding, jobs_by_name)

    def _cleanup_binding(
        self, binding: ExecutionBinding, jobs_by_name: dict[str, dict] | None = None
    ) -> None:
        job_name, uid = binding.name, binding.job_uid
        pods = self._jobs.list_job_pods(job_name)
        view = self._live_view(binding, pods, jobs_by_name)
        if view.job_phase != "Missing":
            self._jobs.delete_job(job_name, uid=uid)
        else:
            # Use exactly the orphan Pod we verified. Never adopt by label alone.
            for pod in pods:
                meta = pod["metadata"]
                self._client.delete("pod", meta["name"], uid=meta["uid"])
        self.wait_pods_gone(job_name)

    def pin_worker_pod(self, session: KubernetesSession) -> str:
        """Return the prepared Pod only if its UID still matches the pin."""
        if not session.pod_name:
            name = self.fresh_worker_pod(session.job_name)
            session.pod_name = name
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
        if session.service_id:
            binding = ExecutionBinding(session.service_id, session.execution_id, session.job_uid)
            pods = self._jobs.list_job_pods(session.job_name)
            view = self._live_view(binding, pods)
            if (
                view.job_phase not in {"Pending", "Active"}
                or view.pod_phase != "Running"
                or pods[0]["metadata"]["uid"] != uid
            ):
                raise KubernetesError("worker identity changed or is no longer running")
        if not session.pod_uid:
            session.pod_uid = uid
        phase = str((pod.get("status") or {}).get("phase") or "")
        if phase != "Running":
            raise KubernetesError(
                f"pinned worker Pod {session.pod_name} is not Running (phase={phase or 'unknown'})"
            )
        return session.pod_name

    def terminate_session(self, session: KubernetesSession) -> None:
        if session.service_id:
            binding = ExecutionBinding(session.service_id, session.execution_id, session.job_uid)
            self._cleanup_binding(binding)
            return
        job = self._jobs.get_job(session.job_name)
        if job is not None:
            verify_owned_labels(
                job, service_id=session.service_id, execution_id=session.execution_id
            )
            uid = self._jobs.job_uid(job)
            if uid != session.job_uid:
                raise OwnershipConflictError("live Job UID does not match the session")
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
        on_cleanup_failed: Callable[[], None] | None,
    ) -> None:
        try:
            if session is not None:
                self.cleanup_session(session)
                return
            if self._jobs.get_job(job_name) is not None:
                # ensure_job failed before we captured a UID. The name alone
                # cannot prove that this is our Job, even with matching labels.
                raise OwnershipConflictError("no verified UID for partially prepared Job")
        except Exception:
            logger.exception("failed to clean up partially prepared Kubernetes Job")
            if on_cleanup_failed is not None:
                on_cleanup_failed()

    def wait_for_worker_pod(
        self, job_name: str, *, timeout_s: float = 120.0,
        binding: ExecutionBinding | None = None,
    ) -> str:
        """Poll until the Job's worker Pod is Running; fail fast on Failed."""
        deadline = time.monotonic() + timeout_s
        interval = self._poll_interval_s
        while time.monotonic() < deadline:
            pods = self._jobs.list_job_pods(job_name)
            if binding and (len(pods) > 1 or binding.stop_hint(self._client)):
                view = self._live_view(binding, pods)
                if view.job_phase in {"Failed", "Complete", "Terminating"}:
                    raise KubernetesError(f"Job {job_name} stopped before staging: {view.job_phase}")
            for pod in pods:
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
            if self._jobs.get_job(job_name) is None and not self._jobs.list_job_pods(job_name):
                return
            time.sleep(interval)
            interval = min(interval * 2, 5.0)
        raise KubernetesTimeoutError(f"Job {job_name} or its Pods did not terminate")
