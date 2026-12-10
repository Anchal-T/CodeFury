"""Run agent and test commands in per-execution Kubernetes Jobs.

The Job's worker Pod mounts a private PVC (repository checkout at
``/workspace``, supervisor results at ``/tmp``), so the reused Docker
worker supervisor runs unchanged via ``kubectl exec`` into the running
pod. Results are collected from the PVC by a short-lived collector Pod
after the Job terminates; a completed Job alone never counts as success —
the collected, identity-bound result JSON and Git bundle must validate.
"""

from __future__ import annotations

import json
import logging
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from orchestrator.config_models import (
    KubernetesRuntimeConfig,
    parse_cpu_millicores,
    parse_memory_bytes,
)
from orchestrator.execution.base_git_bundle import create_base_git_bundle
from orchestrator.execution.docker_runtime import DockerRuntime
from orchestrator.execution.execution_store_models import canonical_request
from orchestrator.execution.executor import ExecutionRequest
from orchestrator.execution.kubernetes_artifacts import parse_collected
from orchestrator.execution.kubernetes_recovery import (
    KubernetesRecovery,
    verify_owned_labels,
)
from orchestrator.execution.kubernetes_client import (
    KubectlClient,
    KubernetesError,
    KubernetesTimeoutError,
    OwnershipConflictError,
)
from orchestrator.execution.kubernetes_job import (
    KubernetesJobManager,
    build_job_manifest,
    job_name_for,
    pvc_name_for,
    safe_label_value,
)
from orchestrator.execution.kubernetes_workspace import (
    KubernetesWorkspaceManager,
    WorkspaceConfig,
)
from orchestrator.execution.runner import Runner, RunnerResult
from orchestrator.execution.runtime import RuntimeReconciliation, RuntimeResult
from orchestrator.execution.tests_runner import TestResult

logger = logging.getLogger(__name__)

_RUNTIME_CONFIG = "/tmp/codefury-request.json"
_RUNTIME_SCRIPT = "/opt/codefury/worker_runtime.py"
_WRITE_CONFIG_SCRIPT = (
    "import sys; from pathlib import Path; "
    f"Path({_RUNTIME_CONFIG!r}).write_text(sys.stdin.read(), encoding='utf-8')"
)

@dataclass
class _KubernetesSession:
    job_name: str
    pvc_name: str
    namespace: str
    execution_id: str
    service_id: str | None
    labels: dict[str, str]
    artifact_dir: Path
    temp_dir: tempfile.TemporaryDirectory[str]
    job_uid: str = ""
    pvc_uid: str = ""
    pod_name: str = ""
    cleaned: bool = False


class KubernetesRuntime:
    """Implement WorkerRuntime with one deterministic Job per execution."""

    kind = "kubernetes"

    def __init__(
        self,
        *,
        kubernetes_config: KubernetesRuntimeConfig,
        client: KubectlClient | None = None,
        job_manager: KubernetesJobManager | None = None,
        workspace: KubernetesWorkspaceManager | None = None,
    ) -> None:
        config = kubernetes_config
        if not config.context:
            raise ValueError("execution.kubernetes.context is required")
        if not config.namespace:
            raise ValueError("execution.kubernetes.namespace is required")
        if not config.storage_class:
            raise ValueError(
                "execution.kubernetes.storage_class is required for the "
                "PVC-based Kubernetes runtime"
            )
        self.config = config
        self._client = client or self._default_client()
        self._jobs = job_manager or KubernetesJobManager(self._client)
        self.workspace = workspace or KubernetesWorkspaceManager(
            self._client,
            self._jobs,
            WorkspaceConfig(
                image=config.image,
                pull_policy=config.pull_policy,
                storage_class=config.storage_class,
                size=config.workspace_size,
            ),
            namespace=config.namespace,
        )
        self._recovery = KubernetesRecovery(
            self._jobs, self._client, poll_interval_s=config.poll_interval_s
        )

    def _default_client(self) -> KubectlClient:
        return KubectlClient(
            context=self.config.context or "",
            namespace=self.config.namespace or "",
            kubectl_bin=self.config.kubectl_bin,
            timeout_s=self.config.api_timeout_s,
        )

    def prepare(
        self,
        request: ExecutionRequest,
        *,
        repo_root: Path,
        worktree: Path,
        execution_id: str | None = None,
        service_id: str | None = None,
        on_container_created: Callable[[str, str], None] | None = None,
        on_cleanup_failed: Callable[[], None] | None = None,
    ) -> object:
        del worktree
        temp_dir = tempfile.TemporaryDirectory(prefix="codefury-k8s-")
        artifact_dir = Path(temp_dir.name)
        execution_component = execution_id or uuid4().hex
        job_name = job_name_for(service_id, execution_component)
        pvc_name = pvc_name_for(job_name)
        labels = {"io.codefury.managed": "true", "io.codefury.runtime": "kubernetes"}
        if service_id is not None:
            labels.update(
                {
                    "io.codefury.service_id": safe_label_value(service_id),
                    "io.codefury.execution_id": safe_label_value(execution_component),
                    "io.codefury.task_id": safe_label_value(request.task_id),
                    "io.codefury.attempt": str(request.attempt),
                }
            )
        _, request_hash = canonical_request(request)
        annotations = {
            "io.codefury.task-id": request.task_id,
            "io.codefury.attempt": str(request.attempt),
            "io.codefury.request-hash": request_hash,
            "io.codefury.repo-id": request.repo_id,
            "io.codefury.base-sha": request.base_sha,
        }
        session: _KubernetesSession | None = None
        try:
            cpu_request, cpu_limit, memory_request, memory_limit = (
                self._effective_limits(request)
            )
            bundle_path = artifact_dir / "base.bundle"
            bundle_path.write_bytes(create_base_git_bundle(repo_root, request.base_sha))
            pvc = self.workspace.stage(
                job_name=job_name,
                pvc_name=pvc_name,
                labels=labels,
                annotations=annotations,
                bundle_path=bundle_path,
                base_sha=request.base_sha,
            )
            manifest = build_job_manifest(
                name=job_name,
                namespace=self.config.namespace or "",
                image=self.config.image,
                pull_policy=self.config.pull_policy,
                pvc_name=pvc_name,
                labels=labels,
                annotations=annotations,
                base_sha=request.base_sha,
                active_deadline_s=int(
                    request.worker_timeout_s + request.test_timeout_s + 300
                ),
                termination_grace_s=self.config.termination_grace_s,
                cpu_request=cpu_request,
                cpu_limit=cpu_limit,
                memory_request=memory_request,
                memory_limit=memory_limit,
                ephemeral_storage=self.config.ephemeral_storage,
            )
            job, _created = self._jobs.ensure_job(manifest)
            session = _KubernetesSession(
                job_name=job_name,
                pvc_name=pvc_name,
                namespace=self.config.namespace or "",
                execution_id=execution_component,
                service_id=service_id,
                labels=labels,
                artifact_dir=artifact_dir,
                temp_dir=temp_dir,
                job_uid=self._jobs.job_uid(job),
                pvc_uid=str((pvc.get("metadata") or {}).get("uid") or ""),
            )
            if on_container_created is not None:
                on_container_created(session.job_uid, f"{session.namespace}/{job_name}")
            session.pod_name = self._wait_for_worker_pod(session)
            return session
        except Exception:
            self._cleanup_failed_prepare(
                session, job_name, pvc_name, service_id, execution_component,
                request, on_cleanup_failed,
            )
            temp_dir.cleanup()
            raise

    def run(
        self, session: object, request: ExecutionRequest, *, runner: Runner
    ) -> RuntimeResult:
        if not isinstance(session, _KubernetesSession):
            raise TypeError("KubernetesRuntime requires a Kubernetes session")
        build_args = getattr(runner, "build_args", None)
        if not callable(build_args):
            raise KubernetesError(
                "Kubernetes runtime requires a command-based runner with build_args()"
            )
        pod = self._fresh_worker_pod(session)
        session.pod_name = pod
        payload = json.dumps(
            {
                "base_sha": request.base_sha,
                "worker_args": build_args(request.prompt),
                "test_command": DockerRuntime._container_test_command(
                    request.test_command
                ),
                "worker_timeout_s": request.worker_timeout_s,
                "test_timeout_s": request.test_timeout_s,
            }
        )
        written = self._client.exec(
            pod,
            ["python", "-c", _WRITE_CONFIG_SCRIPT],
            input_bytes=payload.encode("utf-8"),
        )
        if written.returncode != 0:
            raise KubernetesError(
                "failed to write supervisor config into worker Pod: "
                f"{written.stderr.decode('utf-8', errors='replace')[:500]}"
            )
        deadline = request.worker_timeout_s + request.test_timeout_s + 120.0
        started = time.monotonic()
        try:
            self._client.exec(
                pod,
                ["python", _RUNTIME_SCRIPT, _RUNTIME_CONFIG],
                timeout_s=deadline,
            )
        except KubernetesTimeoutError:
            try:
                self.terminate(session)
            except Exception:
                logger.exception("failed to stop a timed-out Kubernetes Job")
            duration = time.monotonic() - started
            message = "Kubernetes Job execution exceeded its runtime deadline"
            return RuntimeResult(
                worker=RunnerResult(-1, "", message, True, duration),
                tests=TestResult(False, message, timed_out=True),
            )
        # Collection happens only after the Job and its Pods are gone, so
        # the collector never mounts the RWO PVC concurrently with a worker.
        self.terminate(session)
        collected = self.workspace.collect(
            job_name=session.job_name,
            pvc_name=session.pvc_name,
            labels=session.labels,
            dest_dir=session.artifact_dir / "collected",
        )
        artifacts = parse_collected(collected)
        return RuntimeResult(
            worker=artifacts.worker,
            tests=artifacts.tests,
            bundle_path=artifacts.bundle_path,
            transfer_sha=artifacts.transfer_sha,
            blocked_marker=artifacts.blocked_marker,
        )

    def terminate(self, session: object) -> None:
        if not isinstance(session, _KubernetesSession):
            return
        job = self._jobs.get_job(session.job_name)
        if job is not None:
            verify_owned_labels(
                job, service_id=session.service_id, execution_id=session.execution_id
            )
            uid = self._jobs.job_uid(job) or session.job_uid
            self._jobs.delete_job(session.job_name, uid=uid or None)
            session.job_uid = uid
        self._wait_pods_gone(session.job_name)

    def cleanup(self, session: object) -> None:
        if not isinstance(session, _KubernetesSession) or session.cleaned:
            return
        errors: list[str] = []
        try:
            self.terminate(session)
        except Exception as exc:
            errors.append(str(exc))
        try:
            pvc = self._jobs.get_pvc(session.pvc_name)
            if pvc is not None:
                verify_owned_labels(
                    pvc,
                    service_id=session.service_id,
                    execution_id=session.execution_id,
                )
                uid = str((pvc.get("metadata") or {}).get("uid") or "") or session.pvc_uid
                self._jobs.delete_pvc(session.pvc_name, uid=uid or None)
            self._wait_gone("persistentvolumeclaim", session.pvc_name)
        except Exception as exc:
            errors.append(str(exc))
        if errors:
            raise KubernetesError(
                f"Kubernetes cleanup incomplete for {session.job_name}: {errors[0]}"
            )
        session.temp_dir.cleanup()
        session.cleaned = True

    def reconcile(
        self, executions: Sequence[object], *, service_id: str
    ) -> RuntimeReconciliation:
        return self._recovery.reconcile(executions, service_id=service_id)

    def _cleanup_failed_prepare(
        self,
        session: _KubernetesSession | None,
        job_name: str,
        pvc_name: str,
        service_id: str | None,
        execution_component: str,
        request: ExecutionRequest,
        on_cleanup_failed: Callable[[], None] | None,
    ) -> None:
        try:
            if session is not None:
                self.cleanup(session)
                return
            job = self._jobs.get_job(job_name)
            if job is not None and service_id is not None:
                verify_owned_labels(job, service_id=service_id, execution_id=execution_component)
                self._jobs.delete_job(job_name, uid=self._jobs.job_uid(job) or None)
                self._wait_pods_gone(job_name)
            elif job is not None:
                raise OwnershipConflictError(
                    "cannot verify ownership of partially prepared Job without service_id"
                )
            pvc = self._jobs.get_pvc(pvc_name)
            if pvc is not None:
                verify_owned_labels(
                    pvc, service_id=service_id, execution_id=execution_component
                )
                pvc_uid = str((pvc.get("metadata") or {}).get("uid") or "")
                self._jobs.delete_pvc(pvc_name, uid=pvc_uid or None)
                self._wait_gone("persistentvolumeclaim", pvc_name)
        except Exception:
            logger.exception("failed to clean up partially prepared Kubernetes Job")
            if on_cleanup_failed is not None:
                on_cleanup_failed()

    def _effective_limits(
        self, request: ExecutionRequest
    ) -> tuple[str, str, str, str]:
        cpu_limit_m = parse_cpu_millicores(self.config.cpu_limit)
        cpu_request_m = parse_cpu_millicores(self.config.cpu_request)
        memory_limit_b = parse_memory_bytes(self.config.memory_limit)
        memory_request_b = parse_memory_bytes(self.config.memory_request)
        if request.resources is not None:
            if request.resources.cpu_millicores is not None:
                cpu_limit_m = min(cpu_limit_m, request.resources.cpu_millicores)
            if request.resources.memory_bytes is not None:
                memory_limit_b = min(
                    memory_limit_b, request.resources.memory_bytes
                )
        cpu_request_m = min(cpu_request_m, cpu_limit_m)
        memory_request_b = min(memory_request_b, memory_limit_b)
        return (
            f"{cpu_request_m}m",
            f"{cpu_limit_m}m",
            str(memory_request_b),
            str(memory_limit_b),
        )

    def _fresh_worker_pod(self, session: _KubernetesSession) -> str:
        running = [
            str((pod.get("metadata") or {}).get("name") or "")
            for pod in self._jobs.list_job_pods(session.job_name)
            if str((pod.get("status") or {}).get("phase") or "") == "Running"
        ]
        running = [name for name in running if name]
        if len(running) != 1:
            raise KubernetesError(
                f"expected exactly one Running worker Pod for "
                f"{session.job_name}, found {len(running)}"
            )
        return running[0]

    def _wait_for_worker_pod(self, session: _KubernetesSession) -> str:
        deadline = time.monotonic() + 120.0
        interval = max(0.1, self.config.poll_interval_s)
        while time.monotonic() < deadline:
            pods = self._jobs.list_job_pods(session.job_name)
            for pod in pods:
                phase = str((pod.get("status") or {}).get("phase") or "")
                name = str((pod.get("metadata") or {}).get("name") or "")
                if phase == "Running" and name:
                    return name
                if phase == "Failed":
                    raise KubernetesError(
                        f"Kubernetes worker Pod for {session.job_name} failed: "
                        f"{(pod.get('status') or {}).get('message', '')}"
                    )
            time.sleep(interval)
            interval = min(interval * 2, 5.0)
        raise KubernetesTimeoutError(
            f"Kubernetes worker Pod for {session.job_name} did not start in time"
        )

    def _wait_pods_gone(self, job_name: str) -> None:
        deadline = time.monotonic() + 60.0
        interval = max(0.1, self.config.poll_interval_s)
        while time.monotonic() < deadline:
            if not self._jobs.list_job_pods(job_name):
                return
            time.sleep(interval)
            interval = min(interval * 2, 5.0)
        raise KubernetesTimeoutError(f"Pods for Job {job_name} did not terminate")

    def _wait_gone(self, kind: str, name: str) -> None:
        deadline = time.monotonic() + 60.0
        interval = max(0.1, self.config.poll_interval_s)
        while time.monotonic() < deadline:
            if self._client.get(kind, name) is None:
                return
            time.sleep(interval)
            interval = min(interval * 2, 5.0)
        raise KubernetesTimeoutError(f"{kind} {name} did not disappear")
