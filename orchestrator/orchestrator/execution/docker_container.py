"""Docker container creation, resource limits, artifact I/O, and cleanup."""

from __future__ import annotations

import logging
import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from orchestrator.config_models import DockerRuntimeConfig
from orchestrator.execution.executor import ExecutionRequest
from orchestrator.execution.git_object_store import (
    git_object_format,
    git_object_store_paths,
)

logger = logging.getLogger(__name__)

_WORKER_UID = 10001
_WORKSPACE = "/workspace"


class DockerRuntimeError(RuntimeError):
    """Raised when Docker cannot prepare or collect an execution container."""


@dataclass
class _DockerSession:
    container_id: str
    artifact_dir: Path
    temp_dir: tempfile.TemporaryDirectory[str]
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

    def prepare(self, request: ExecutionRequest, *, repo_root: Path) -> _DockerSession:
        temp_dir = tempfile.TemporaryDirectory(prefix="codefury-docker-")
        artifact_dir = Path(temp_dir.name)
        container_name = f"codefury-worker-{uuid4().hex}"
        container_id = ""
        session: _DockerSession | None = None
        try:
            memory_bytes = self._memory_limit_bytes(request)
            cpu_limit = self._cpu_limit_for(request)
            object_format = git_object_format(repo_root)
            object_stores = git_object_store_paths(repo_root)
            worker_uid, worker_gid = self._worker_identity(object_stores)
            args = [
                "create",
                "--name",
                container_name,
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
            created = self.run_command(args)
            container_id = created.stdout.strip()
            if not container_id:
                raise DockerRuntimeError("Docker returned an empty container ID")
            session = _DockerSession(container_id, artifact_dir, temp_dir)
            self.run_command(["start", container_id])
            session.started = True
            self.run_command(
                [
                    "exec",
                    container_id,
                    "git",
                    "init",
                    "--quiet",
                    f"--object-format={object_format}",
                    _WORKSPACE,
                ]
            )
            self.run_command(
                [
                    "exec",
                    container_id,
                    "mkdir",
                    "-p",
                    f"{_WORKSPACE}/.git/objects/info",
                ]
            )
            alternates = "".join(
                f"/codefury/cache/objects/{index}\n"
                for index, _ in enumerate(object_stores)
            )
            self.run_command(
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
            self.run_command(
                [
                    "exec",
                    container_id,
                    "git",
                    "-C",
                    _WORKSPACE,
                    "checkout",
                    "--detach",
                    request.base_sha,
                ]
            )
            self.run_command(
                [
                    "exec",
                    container_id,
                    "git",
                    "-C",
                    _WORKSPACE,
                    "config",
                    "user.name",
                    "CodeFury Worker",
                ]
            )
            self.run_command(
                [
                    "exec",
                    container_id,
                    "git",
                    "-C",
                    _WORKSPACE,
                    "config",
                    "user.email",
                    "worker@codefury.invalid",
                ]
            )
            return session
        except Exception:
            if session is not None:
                try:
                    self.cleanup(session)
                except Exception:
                    logger.exception("failed to clean up partially prepared container")
            else:
                try:
                    self.run_command(
                        ["rm", "--force", container_id or container_name],
                        check=False,
                        timeout=30.0,
                    )
                except Exception:
                    logger.exception("failed to remove partially prepared container")
                temp_dir.cleanup()
            raise

    def terminate(self, session: object) -> None:
        if not isinstance(session, _DockerSession) or not session.started:
            return
        inspected = self.run_command(
            ["inspect", "--format", "{{.State.Running}}", session.container_id]
        )
        if inspected.stdout.strip().lower() == "true":
            self.run_command(
                ["stop", "--time", "2", session.container_id], timeout=15.0
            )

    def cleanup(self, session: object) -> None:
        if not isinstance(session, _DockerSession) or session.cleaned:
            return
        try:
            removed = self.run_command(
                ["rm", "--force", session.container_id], check=False, timeout=30.0
            )
            if (
                removed.returncode != 0
                and "no such container" not in removed.stderr.lower()
            ):
                raise DockerRuntimeError(
                    f"Docker could not remove container {session.container_id}: "
                    f"{removed.stderr.strip()}"
                )
        finally:
            session.temp_dir.cleanup()
            session.cleaned = True

    def collect_artifact(
        self, container_id: str, source_path: str, destination: Path
    ) -> None:
        try:
            with destination.open("wb") as output:
                result = subprocess.run(
                    [self.docker_binary, "exec", container_id, "cat", source_path],
                    stdout=output,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                    timeout=300.0,
                )
        except FileNotFoundError as exc:
            raise DockerRuntimeError(
                f"Docker CLI not found: {self.docker_binary!r}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            destination.unlink(missing_ok=True)
            raise DockerRuntimeError(
                f"timed out collecting {source_path} from container {container_id}"
            ) from exc
        except OSError as exc:
            destination.unlink(missing_ok=True)
            raise DockerRuntimeError(
                f"could not collect container artifact: {exc}"
            ) from exc
        if result.returncode != 0:
            destination.unlink(missing_ok=True)
            detail = result.stderr.strip()
            raise DockerRuntimeError(
                f"could not collect {source_path} from container {container_id}: {detail}"
            )

    def run_command(
        self,
        args: list[str],
        *,
        timeout: float = 60.0,
        check: bool = True,
        input_text: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        try:
            result = subprocess.run(
                [self.docker_binary, *args],
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                input=input_text,
                check=False,
                timeout=timeout,
            )
        except FileNotFoundError as exc:
            raise DockerRuntimeError(
                f"Docker CLI not found: {self.docker_binary!r}"
            ) from exc
        except subprocess.TimeoutExpired:
            raise
        except OSError as exc:
            raise DockerRuntimeError(f"could not run Docker CLI: {exc}") from exc
        if check and result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip()
            raise DockerRuntimeError(
                f"docker {' '.join(args[:3])} failed ({result.returncode}): {detail}"
            )
        return result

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
