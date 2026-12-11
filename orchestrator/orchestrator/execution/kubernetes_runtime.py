"""Run agent and test commands in per-execution Kubernetes Jobs.

One sleep-sentinel worker Pod per execution (Docker parity): the
controller copies the base bundle in, unpacks it at the exact base SHA
with a single in-pod script, execs the reused worker supervisor, and
copies results back out while the Pod still runs. A completed Job alone
never counts as success — the collected result and Git bundle must
validate before anything is reported.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import re
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from orchestrator.config_models import KubernetesRuntimeConfig
from orchestrator.execution.base_git_bundle import create_base_git_bundle
from orchestrator.execution.docker_runtime import DockerRuntime
from orchestrator.execution.execution_store_models import canonical_request
from orchestrator.execution.executor import ExecutionRequest
from orchestrator.execution.kubernetes_client import (
    KubectlClient,
    KubernetesError,
    KubernetesTimeoutError,
    OwnershipConflictError,
    decode_output,
)
from orchestrator.execution.kubernetes_job import KubernetesJobManager
from orchestrator.execution.kubernetes_manifests import (
    FETCH_UNPACK_SCRIPT,
    UNPACK_SCRIPT,
    build_job_manifest,
    effective_resource_limits,
    job_name_for,
    safe_label_value,
)
from orchestrator.execution.kubernetes_recovery import (
    KubernetesRecovery,
    verify_owned_labels,
)
from orchestrator.execution.runner import Runner, RunnerResult
from orchestrator.execution.runtime import RuntimeReconciliation, RuntimeResult
from orchestrator.execution.tests_runner import TestResult

logger = logging.getLogger(__name__)

_RUNTIME_CONFIG = "/tmp/codefury-request.json"
_RUNTIME_SCRIPT = "/opt/codefury/worker_runtime.py"
_BUNDLE_REMOTE = "/tmp/base.bundle"
_WORKSPACE = "/workspace"
_WRITE_CONFIG_SCRIPT = (
    "import sys; from pathlib import Path; "
    f"Path({_RUNTIME_CONFIG!r}).write_text(sys.stdin.read(), encoding='utf-8')"
)
_FULL_SHA_RE = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")


def _repo_cache_key(repo_id: str) -> str:
    return hashlib.sha256(repo_id.encode("utf-8")).hexdigest()[:32]


@dataclass
class _KubernetesSession:
    job_name: str
    namespace: str
    execution_id: str
    service_id: str | None
    labels: dict[str, str]
    artifact_dir: Path
    temp_dir: tempfile.TemporaryDirectory[str]
    job_uid: str = ""
    pod_name: str = ""
    pod_uid: str = ""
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
    ) -> None:
        config = kubernetes_config
        if not config.context:
            raise ValueError("execution.kubernetes.context is required")
        if not config.namespace:
            raise ValueError("execution.kubernetes.namespace is required")
        self.config = config
        self._client = client or KubectlClient(
            context=config.context,
            namespace=config.namespace,
            kubectl_bin=config.kubectl_bin,
            timeout_s=config.api_timeout_s,
        )
        self._jobs = job_manager or KubernetesJobManager(self._client)
        self._recovery = KubernetesRecovery(
            self._jobs, self._client, poll_interval_s=config.poll_interval_s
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
            resources = request.resources
            cpu_request, cpu_limit, memory_request, memory_limit = (
                effective_resource_limits(
                    cpu_request=self.config.cpu_request,
                    cpu_limit=self.config.cpu_limit,
                    memory_request=self.config.memory_request,
                    memory_limit=self.config.memory_limit,
                    cpu_millicores=resources.cpu_millicores if resources else None,
                    memory_bytes=resources.memory_bytes if resources else None,
                )
            )
            manifest = build_job_manifest(
                name=job_name,
                namespace=self.config.namespace or "",
                image=self.config.image,
                pull_policy=self.config.pull_policy,
                labels=labels,
                annotations=annotations,
                active_deadline_s=int(
                    request.worker_timeout_s + request.test_timeout_s + 300
                ),
                termination_grace_s=self.config.termination_grace_s,
                cpu_request=cpu_request,
                cpu_limit=cpu_limit,
                memory_request=memory_request,
                memory_limit=memory_limit,
                ephemeral_storage=self.config.ephemeral_storage,
                workspace_size=self.config.workspace_size,
            )
            job, _created = self._jobs.ensure_job(manifest)
            session = _KubernetesSession(
                job_name=job_name,
                namespace=self.config.namespace or "",
                execution_id=execution_component,
                service_id=service_id,
                labels=labels,
                artifact_dir=artifact_dir,
                temp_dir=temp_dir,
                job_uid=self._jobs.job_uid(job),
            )
            if on_container_created is not None:
                on_container_created(session.job_uid, f"{session.namespace}/{job_name}")
            session.pod_name = self._recovery.wait_for_worker_pod(job_name)
            pod_obj = self._client.get("pod", session.pod_name)
            if pod_obj is None:
                raise KubernetesTimeoutError(
                    f"worker Pod {session.pod_name} disappeared before staging"
                )
            session.pod_uid = str((pod_obj.get("metadata") or {}).get("uid") or "")
            discovered = (
                self._discover_cache_pod(session) if self.config.cache_enabled else None
            )
            handled, discovered = self._try_cache_stage(session, request, discovered)
            if handled:
                return session
            bundle_bytes = create_base_git_bundle(repo_root, request.base_sha)
            bundle_path = artifact_dir / "base.bundle"
            bundle_path.write_bytes(bundle_bytes)
            bundle_digest = hashlib.sha256(bundle_bytes).hexdigest()
            self._client.cp_to_pod(
                session.pod_name, bundle_path, _BUNDLE_REMOTE, timeout_s=300
            )
            self._exec_checked(
                session.pod_name,
                ["python", "-", _BUNDLE_REMOTE, request.base_sha, _WORKSPACE],
                input_bytes=UNPACK_SCRIPT.encode("utf-8"),
                timeout_s=300,
            )
            self._populate_cache(
                session, request, bundle_path, digest=bundle_digest, discovered=discovered
            )
            return session
        except Exception:
            self._cleanup_failed_prepare(
                session, job_name, service_id, execution_component, on_cleanup_failed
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
        pod = self._pinned_pod(session)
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
        self._exec_checked(
            pod,
            ["python", "-c", _WRITE_CONFIG_SCRIPT],
            input_bytes=payload.encode("utf-8"),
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
        return self._collect(session, pod)

    def _pinned_pod(self, session: _KubernetesSession) -> str:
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

    def _collect(self, session: _KubernetesSession, pod: str) -> RuntimeResult:
        self._pinned_pod(session)
        result_path = session.artifact_dir / "result.json"
        self._client.cp_from_pod(
            pod, "/tmp/codefury-result.json", result_path, timeout_s=120
        )
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            worker = DockerRuntime._worker_result(payload["worker"])
            tests = DockerRuntime._test_result(payload["tests"])
            transfer_sha = payload["transfer_sha"]
            blocked_marker = payload["blocked_marker"]
            if not isinstance(blocked_marker, bool):
                raise TypeError("blocked_marker must be a boolean")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise KubernetesError(f"invalid Kubernetes result: {exc}") from exc
        bundle_path: Path | None = None
        if transfer_sha is not None:
            if not isinstance(transfer_sha, str) or not _FULL_SHA_RE.fullmatch(
                transfer_sha
            ):
                raise KubernetesError("Kubernetes Job returned an invalid transfer SHA")
            bundle_path = session.artifact_dir / "result.bundle"
            self._client.cp_from_pod(
                pod, "/tmp/codefury-result.bundle", bundle_path, timeout_s=120
            )
            if not bundle_path.is_file() or bundle_path.stat().st_size == 0:
                raise KubernetesError("Kubernetes Job transfer bundle is missing or empty")
        return RuntimeResult(
            worker=worker,
            tests=tests,
            bundle_path=bundle_path,
            transfer_sha=transfer_sha,
            blocked_marker=blocked_marker,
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
            if not uid:
                raise OwnershipConflictError(
                    f"Job {session.job_name} has no UID to verify before deletion"
                )
            self._jobs.delete_job(session.job_name, uid=uid)
            session.job_uid = uid
        self._recovery.wait_pods_gone(session.job_name)

    def cleanup(self, session: object) -> None:
        if not isinstance(session, _KubernetesSession) or session.cleaned:
            return
        try:
            self.terminate(session)
        except Exception as exc:
            raise KubernetesError(
                f"Kubernetes cleanup incomplete for {session.job_name}: {exc}"
            ) from exc
        session.temp_dir.cleanup()
        session.cleaned = True

    def reconcile(
        self, executions: Sequence[object], *, service_id: str
    ) -> RuntimeReconciliation:
        return self._recovery.reconcile(executions, service_id=service_id)

    def _exec_checked(
        self,
        pod: str,
        argv: list[str],
        *,
        input_bytes: bytes | None = None,
        timeout_s: float | None = None,
    ) -> None:
        result = self._client.exec(
            pod, argv, input_bytes=input_bytes, timeout_s=timeout_s
        )
        if result.returncode != 0:
            detail = decode_output(result.stderr).strip()[-500:]
            raise KubernetesError(
                f"exec {' '.join(argv[:2])} failed in pod {pod} "
                f"(exit {result.returncode}): {detail}"
            )

    def _discover_cache_pod(
        self, session: _KubernetesSession
    ) -> tuple[str, str] | None:
        try:
            worker = self._client.get("pod", session.pod_name)
            worker_node = ""
            if worker is not None:
                worker_node = str((worker.get("spec") or {}).get("nodeName") or "")
            if not worker_node:
                return None
            candidates = self._client.list(
                "pod", selector="app=codefury-git-cache"
            )
        except KubernetesError:
            return None
        for pod in candidates:
            metadata = pod.get("metadata") or {}
            if metadata.get("deletionTimestamp"):
                continue
            if str((pod.get("status") or {}).get("phase") or "") != "Running":
                continue
            if str((pod.get("spec") or {}).get("nodeName") or "") != worker_node:
                continue
            pod_ip = str((pod.get("status") or {}).get("podIP") or "")
            pod_name = str(metadata.get("name") or "")
            if not pod_ip or not pod_name:
                continue
            return pod_name, f"http://{pod_ip}:{self.config.cache_port}"
        return None

    def _cache_token(self) -> str | None:
        try:
            secret = self._client.get("secret", self.config.cache_secret_name)
            if secret is None:
                return None
            raw = (secret.get("data") or {}).get("token")
            if not isinstance(raw, str) or not raw:
                return None
            decoded = base64.b64decode(raw, validate=True).decode("utf-8").strip()
        except Exception:
            return None
        return decoded or None

    def _try_cache_stage(
        self,
        session: _KubernetesSession,
        request: ExecutionRequest,
        discovered: tuple[str, str] | None,
    ) -> tuple[bool, tuple[str, str] | None]:
        if not self.config.cache_enabled:
            return False, discovered
        token_copied = False
        try:
            if discovered is None:
                discovered = self._discover_cache_pod(session)
            if discovered is None:
                return False, None
            shared_token = self._cache_token()
            if shared_token is None:
                return False, discovered
            _cache_pod_name, url = discovered
            key = _repo_cache_key(request.repo_id)
            derived = hmac.new(
                shared_token.encode("utf-8"), key.encode("utf-8"), hashlib.sha256
            ).hexdigest()
            token_file = session.artifact_dir / "cache-token"
            token_file.write_text(derived, encoding="utf-8")
            try:
                self._client.cp_to_pod(
                    session.pod_name, token_file, "/tmp/.cache-token", timeout_s=30
                )
                token_copied = True
                result = self._client.exec(
                    session.pod_name,
                    [
                        "python",
                        "-",
                        url,
                        "/tmp/.cache-token",
                        key,
                        request.base_sha,
                        _BUNDLE_REMOTE,
                        _WORKSPACE,
                    ],
                    input_bytes=FETCH_UNPACK_SCRIPT.encode("utf-8"),
                    timeout_s=300,
                )
            finally:
                token_file.unlink(missing_ok=True)
                if token_copied:
                    try:
                        self._client.exec(
                            session.pod_name,
                            ["rm", "-f", "/tmp/.cache-token"],
                            timeout_s=30,
                        )
                    except Exception:
                        pass
            return result.returncode == 0, discovered
        except Exception:
            logger.debug(
                "cache stage failed; falling back to local bundle", exc_info=True
            )
            return False, discovered

    def _populate_cache(
        self,
        session: _KubernetesSession,
        request: ExecutionRequest,
        bundle_path: Path,
        *,
        digest: str,
        discovered: tuple[str, str] | None,
    ) -> None:
        if not self.config.cache_enabled:
            return
        try:
            if discovered is None:
                return
            cache_pod_name, _url = discovered
            key = _repo_cache_key(request.repo_id)
            tmp_remote = f"/cache/.tmp/{uuid4().hex}.bundle"
            self._client.cp_to_pod(
                cache_pod_name, bundle_path, tmp_remote, timeout_s=300
            )
            result = self._client.exec(
                cache_pod_name,
                [
                    "python",
                    "/opt/codefury/cache_server.py",
                    "publish",
                    tmp_remote,
                    key,
                    request.base_sha,
                    digest,
                ],
                timeout_s=300,
            )
            if result.returncode != 0:
                detail = decode_output(result.stderr).strip()[-500:]
                logger.warning(
                    "cache publish failed for repo %s sha %s (exit %s): %s",
                    request.repo_id,
                    request.base_sha,
                    result.returncode,
                    detail,
                )
        except Exception:
            logger.warning(
                "cache populate failed for repo %s sha %s",
                request.repo_id,
                request.base_sha,
                exc_info=True,
            )

    def _cleanup_failed_prepare(
        self,
        session: _KubernetesSession | None,
        job_name: str,
        service_id: str | None,
        execution_component: str,
        on_cleanup_failed: Callable[[], None] | None,
    ) -> None:
        try:
            if session is not None:
                self.cleanup(session)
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
                self._recovery.wait_pods_gone(job_name)
        except Exception:
            logger.exception("failed to clean up partially prepared Kubernetes Job")
            if on_cleanup_failed is not None:
                on_cleanup_failed()
