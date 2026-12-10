"""Run agent and test commands inside prepared Docker worker containers."""

from __future__ import annotations

import json
import logging
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from orchestrator.config_models import DockerRuntimeConfig
from orchestrator.execution.docker_cli import (
    DockerRuntimeError,
    collect_container_artifact,
    run_docker,
)
from orchestrator.execution.docker_container import (
    DockerContainerManager,
    _DockerSession,
)
from orchestrator.execution.executor import ExecutionRequest
from orchestrator.execution.runner import Runner, RunnerResult
from orchestrator.execution.runtime import RuntimeReconciliation, RuntimeResult
from orchestrator.execution.tests_runner import TestResult

logger = logging.getLogger(__name__)

_RUNTIME_CONFIG = "/tmp/codefury-request.json"
_RUNTIME_SCRIPT = "/opt/codefury/worker_runtime.py"
_FULL_SHA_RE = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")
_PYTHON_EXECUTABLE_RE = re.compile(r"^python(?:3(?:\.\d+)*)?(?:\.exe)?$", re.IGNORECASE)


class DockerRuntime:
    """Implement WorkerRuntime by delegating container lifecycle to its manager."""

    kind = "docker"

    def __init__(
        self, *, docker_config: DockerRuntimeConfig, docker_binary: str = "docker"
    ) -> None:
        self.docker_binary = docker_binary
        self._containers = DockerContainerManager(
            docker_config, docker_binary=docker_binary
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
        return self._containers.prepare(
            request,
            repo_root=repo_root,
            execution_id=execution_id,
            service_id=service_id,
            on_container_created=on_container_created,
            on_cleanup_failed=on_cleanup_failed,
        )

    def reconcile(
        self, executions: Sequence[object], *, service_id: str
    ) -> RuntimeReconciliation:
        return self._containers.reconcile(executions, service_id=service_id)

    def run(
        self, session: object, request: ExecutionRequest, *, runner: Runner
    ) -> RuntimeResult:
        if not isinstance(session, _DockerSession):
            raise TypeError("DockerRuntime requires a Docker session")
        build_args = getattr(runner, "build_args", None)
        if not callable(build_args):
            raise DockerRuntimeError(
                "Docker runtime requires a command-based runner with build_args()"
            )
        config_payload = json.dumps(
            {
                "base_sha": request.base_sha,
                "worker_args": build_args(request.prompt),
                "test_command": self._container_test_command(request.test_command),
                "worker_timeout_s": request.worker_timeout_s,
                "test_timeout_s": request.test_timeout_s,
            }
        )
        run_docker(
            self.docker_binary,
            [
                "exec",
                "-i",
                session.container_id,
                "python",
                "-c",
                "import sys; from pathlib import Path; "
                + "Path('/tmp/codefury-request.json').write_text("
                + "sys.stdin.read(), encoding='utf-8')",
            ],
            input_text=config_payload,
        )
        deadline = request.worker_timeout_s + request.test_timeout_s + 120.0
        started = time.monotonic()
        try:
            run_docker(
                self.docker_binary,
                [
                    "exec",
                    session.container_id,
                    "python",
                    _RUNTIME_SCRIPT,
                    _RUNTIME_CONFIG,
                ],
                timeout=deadline,
            )
        except subprocess.TimeoutExpired:
            try:
                self.terminate(session)
            except Exception:
                logger.exception("failed to stop a timed-out worker container")
            duration = time.monotonic() - started
            message = "container execution exceeded its runtime deadline"
            return RuntimeResult(
                worker=RunnerResult(-1, "", message, True, duration),
                tests=TestResult(False, message, timed_out=True),
            )

        result_path = session.artifact_dir / "result.json"
        collect_container_artifact(
            self.docker_binary,
            session.container_id,
            "/tmp/codefury-result.json",
            result_path,
        )
        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            worker = self._worker_result(payload["worker"])
            tests = self._test_result(payload["tests"])
            transfer_sha = payload["transfer_sha"]
            blocked_marker = payload["blocked_marker"]
            if not isinstance(blocked_marker, bool):
                raise TypeError("blocked_marker must be a boolean")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise DockerRuntimeError(f"invalid container result: {exc}") from exc

        bundle_path: Path | None = None
        if transfer_sha is not None:
            if not isinstance(transfer_sha, str) or not _FULL_SHA_RE.fullmatch(
                transfer_sha
            ):
                raise DockerRuntimeError("container returned an invalid transfer SHA")
            bundle_path = session.artifact_dir / "result.bundle"
            collect_container_artifact(
                self.docker_binary,
                session.container_id,
                "/tmp/codefury-result.bundle",
                bundle_path,
            )
        return RuntimeResult(
            worker=worker,
            tests=tests,
            bundle_path=bundle_path,
            transfer_sha=transfer_sha,
            blocked_marker=blocked_marker,
        )

    def terminate(self, session: object) -> None:
        self._containers.terminate(session)

    def cleanup(self, session: object) -> None:
        self._containers.cleanup(session)

    @staticmethod
    def _container_test_command(command: tuple[str, ...]) -> list[str]:
        """Preserve test argv while mapping host Python paths to image Python."""
        mapped = list(command)
        executable = mapped[0].replace("\\", "/").rsplit("/", 1)[-1]
        if _PYTHON_EXECUTABLE_RE.fullmatch(executable):
            mapped[0] = "python"
        return mapped

    @staticmethod
    def _worker_result(payload: Any) -> RunnerResult:
        if not isinstance(payload, dict):
            raise TypeError("worker result must be an object")
        return RunnerResult(
            returncode=int(payload["returncode"]),
            stdout=str(payload["stdout"]),
            stderr=str(payload["stderr"]),
            timed_out=bool(payload["timed_out"]),
            duration_s=float(payload["duration_s"]),
        )

    @staticmethod
    def _test_result(payload: Any) -> TestResult:
        if not isinstance(payload, dict):
            raise TypeError("test result must be an object")
        return TestResult(
            passed=bool(payload["passed"]),
            output=str(payload["output"]),
            timed_out=bool(payload["timed_out"]),
            returncode=(
                None if payload["returncode"] is None else int(payload["returncode"])
            ),
        )
