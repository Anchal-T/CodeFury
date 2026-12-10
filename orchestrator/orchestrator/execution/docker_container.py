"""Docker container preparation and disposal for one worker execution."""

from __future__ import annotations

import logging
import math
import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from orchestrator.config_models import DockerRuntimeConfig
from orchestrator.execution.docker_cli import DockerRuntimeError, run_docker
from orchestrator.execution.docker_recovery import (
    reconcile_service_containers,
    remove_owned_container_by_name,
)
from orchestrator.execution.executor import ExecutionRequest
from orchestrator.execution.git_object_store import (
    git_object_format,
    git_object_store_paths,
)
from orchestrator.execution.runtime import RuntimeReconciliation

logger = logging.getLogger(__name__)

_WORKER_UID = 10001
_WORKSPACE = "/workspace"


@dataclass
class _DockerSession:
    container_id: str
    artifact_dir: Path
    temp_dir: tempfile.TemporaryDirectory[str]
    container_name: str = ""
    started: bool = False
    cleaned: bool = False


class DockerContainerManager:
    """Own one container's prepared checkout and disposal lifecycle."""

    def __init__(
        self, config: DockerRuntimeConfig, *, docker_binary: str = "docker"
    ) -> None:
        if config.network != "none":
            raise ValueError("Docker workers must use network='none'")
        self.config = config
        self.docker_binary = docker_binary

    def prepare(
        self,
        request: ExecutionRequest,
        *,
        repo_root: Path,
        execution_id: str | None = None,
        service_id: str | None = None,
        on_container_created: Callable[[str, str], None] | None = None,
        on_cleanup_failed: Callable[[], None] | None = None,
    ) -> _DockerSession:
        temp_dir = tempfile.TemporaryDirectory(prefix="codefury-docker-")
        artifact_dir = Path(temp_dir.name)
        execution_component = execution_id or uuid4().hex
        container_name = (
            f"codefury-worker-{service_id[:12]}-{execution_component}"
            if service_id is not None
            else f"codefury-worker-{execution_component}"
        )
        container_id = ""
        session: _DockerSession | None = None
        try:
            memory_bytes = self._memory_limit_bytes(request)
            cpu_limit = self._cpu_limit_for(request)
            object_format = git_object_format(repo_root)
            object_stores = git_object_store_paths(repo_root)
            worker_uid, worker_gid = self._worker_identity(object_stores)
            args = ["create", "--name", container_name]
            if service_id is not None:
                args.extend(
                    [
                        "--label",
                        "io.codefury.managed=true",
                        "--label",
                        f"io.codefury.service_id={service_id}",
                        "--label",
                        f"io.codefury.execution_id={execution_component}",
                        "--label",
                        f"io.codefury.task_id={request.task_id}",
                        "--label",
                        f"io.codefury.attempt={request.attempt}",
                    ]
                )
            args.extend(
                [
                    "--label",
                    "io.codefury.runtime=docker",
                    "--network",
                    "none",
                    "--cpus",
                    format(cpu_limit, "g"),
                    "--memory",
                    f"{memory_bytes}b",
                    "--memory-swap",
                    f"{memory_bytes}b",
                    "--pids-limit",
                    "256",
                    "--cap-drop",
                    "ALL",
                    "--security-opt",
                    "no-new-privileges",
                    "--read-only",
                    "--user",
                    f"{worker_uid}:{worker_gid}",
                    "--tmpfs",
                    f"{_WORKSPACE}:rw,nosuid,nodev,exec,uid={worker_uid},gid={worker_gid},size={memory_bytes}",
                    "--tmpfs",
                    f"/tmp:rw,nosuid,nodev,uid={worker_uid},gid={worker_gid},size={memory_bytes}",
                ]
            )
            for index, object_store in enumerate(object_stores):
                if "," in str(object_store):
                    raise DockerRuntimeError(
                        f"Git object-store paths may not contain commas: {object_store}"
                    )
                args.extend(
                    [
                        "--mount",
                        f"type=bind,source={object_store},target=/codefury/cache/objects/{index},readonly",
                    ]
                )
            args.extend(
                [
                    self.config.image,
                    "python",
                    "-c",
                    "import time; time.sleep(10**8)",
                ]
            )
            created = run_docker(self.docker_binary, args)
            container_id = created.stdout.strip()
            if not container_id:
                raise DockerRuntimeError("Docker returned an empty container ID")
            session = _DockerSession(
                container_id, artifact_dir, temp_dir, container_name=container_name
            )
            if on_container_created is not None:
                on_container_created(container_id, container_name)
            run_docker(self.docker_binary, ["start", container_id])
            session.started = True
            run_docker(
                self.docker_binary,
                [
                    "exec",
                    container_id,
                    "git",
                    "init",
                    "--quiet",
                    f"--object-format={object_format}",
                    _WORKSPACE,
                ],
            )
            run_docker(
                self.docker_binary,
                [
                    "exec",
                    container_id,
                    "mkdir",
                    "-p",
                    f"{_WORKSPACE}/.git/objects/info",
                ],
            )
            alternates = "".join(
                f"/codefury/cache/objects/{index}\n"
                for index, _ in enumerate(object_stores)
            )
            run_docker(
                self.docker_binary,
                [
                    "exec",
                    "-i",
                    container_id,
                    "python",
                    "-c",
                    "import sys; from pathlib import Path; "
                    + "Path('/workspace/.git/objects/info/alternates').write_text("
                    + "sys.stdin.read(), encoding='utf-8')",
                ],
                input_text=alternates,
            )
            run_docker(
                self.docker_binary,
                [
                    "exec",
                    container_id,
                    "git",
                    "-C",
                    _WORKSPACE,
                    "checkout",
                    "--detach",
                    request.base_sha,
                ],
            )
            run_docker(
                self.docker_binary,
                [
                    "exec",
                    container_id,
                    "git",
                    "-C",
                    _WORKSPACE,
                    "config",
                    "user.name",
                    "CodeFury Worker",
                ],
            )
            run_docker(
                self.docker_binary,
                [
                    "exec",
                    container_id,
                    "git",
                    "-C",
                    _WORKSPACE,
                    "config",
                    "user.email",
                    "worker@codefury.invalid",
                ],
            )
            return session
        except Exception:
            if session is not None:
                try:
                    self.cleanup(session)
                except Exception:
                    logger.exception("failed to clean up partially prepared container")
                    if on_cleanup_failed is not None:
                        on_cleanup_failed()
            else:
                try:
                    if service_id is not None:
                        remove_owned_container_by_name(
                            self.docker_binary,
                            container_name,
                            service_id=service_id,
                            execution_id=execution_component,
                            task_id=request.task_id,
                            attempt=request.attempt,
                        )
                    else:
                        run_docker(
                            self.docker_binary,
                            ["rm", "--force", container_id or container_name],
                            check=False,
                            timeout=30.0,
                        )
                except Exception:
                    logger.exception("failed to remove partially prepared container")
                    if on_cleanup_failed is not None:
                        on_cleanup_failed()
                temp_dir.cleanup()
            raise

    def reconcile(
        self, executions: Sequence[object], *, service_id: str
    ) -> RuntimeReconciliation:
        eligible: list[object] = []
        errors: dict[str, str] = {}
        for execution in executions:
            execution_id = getattr(execution, "execution_id", None)
            runtime_kind = getattr(execution, "runtime_kind", None)
            state = getattr(execution, "state", None)
            cleanup_pending = bool(getattr(execution, "cleanup_pending", False))
            if runtime_kind == "process":
                if isinstance(execution_id, str) and (
                    state == "running"
                    or cleanup_pending
                    or getattr(execution, "container_id", None)
                    or getattr(execution, "container_name", None)
                ):
                    errors[execution_id] = (
                        "process cleanup cannot be confirmed by Docker runtime"
                    )
                continue
            if runtime_kind == "kubernetes":
                if isinstance(execution_id, str) and (
                    state == "running"
                    or cleanup_pending
                    or getattr(execution, "container_id", None)
                    or getattr(execution, "container_name", None)
                ):
                    errors[execution_id] = (
                        "Kubernetes cleanup cannot be confirmed by Docker runtime"
                    )
                continue
            eligible.append(execution)
        docker_result = reconcile_service_containers(
            self.docker_binary, eligible, service_id=service_id
        )
        errors.update(docker_result.cleanup_errors)
        return RuntimeReconciliation(docker_result.cleaned_execution_ids, errors)

    def terminate(self, session: object) -> None:
        if not isinstance(session, _DockerSession) or not session.started:
            return
        inspected = run_docker(
            self.docker_binary,
            ["inspect", "--format", "{{.State.Running}}", session.container_id],
        )
        if inspected.stdout.strip().lower() == "true":
            run_docker(
                self.docker_binary,
                ["stop", "--time", "2", session.container_id],
                timeout=15.0,
            )

    def cleanup(self, session: object) -> None:
        if not isinstance(session, _DockerSession) or session.cleaned:
            return
        removed = run_docker(
            self.docker_binary,
            ["rm", "--force", session.container_id],
            check=False,
            timeout=30.0,
        )
        if (
            removed.returncode != 0
            and "no such container" not in removed.stderr.lower()
        ):
            raise DockerRuntimeError(
                f"Docker could not remove container {session.container_id}: "
                f"{removed.stderr.strip()}"
            )
        session.temp_dir.cleanup()
        session.cleaned = True

    def _cpu_limit_for(self, request: ExecutionRequest) -> float:
        limit = self.config.cpu_limit
        if (
            request.resources is not None
            and request.resources.cpu_millicores is not None
        ):
            limit = min(limit, request.resources.cpu_millicores / 1000)
        if not math.isfinite(limit) or limit < 0.01:
            raise DockerRuntimeError(
                "Docker CPU limit must be finite and at least 10 millicores"
            )
        return limit

    @staticmethod
    def _worker_identity(object_stores: tuple[Path, ...]) -> tuple[int, int]:
        """Use the unprivileged cache owner when mounted-object modes require it."""
        if os.name == "posix":
            owners = {
                (store.stat().st_uid, store.stat().st_gid) for store in object_stores
            }
            if len(owners) != 1:
                raise DockerRuntimeError(
                    "Git object stores must share one owner for container access"
                )
            uid, gid = next(iter(owners))
            if uid != 0:
                return uid, gid
        return _WORKER_UID, _WORKER_UID

    def _memory_limit_bytes(self, request: ExecutionRequest) -> int:
        limit = self.config.memory_limit_mb * 1024 * 1024
        if request.resources is not None and request.resources.memory_bytes is not None:
            limit = min(limit, request.resources.memory_bytes)
        if limit < 6 * 1024 * 1024:
            raise DockerRuntimeError("Docker memory limit must be at least 6 MiB")
        return limit
