"""Host-process runtime preserving the existing local execution behavior."""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from pathlib import Path

from orchestrator.execution.executor import ExecutionRequest
from orchestrator.execution.runner import Runner
from orchestrator.execution.runtime import RuntimeReconciliation, RuntimeResult
from orchestrator.execution.tests_runner import run_tests


class ProcessRuntime:
    """Run the agent and tests directly in the service-owned worktree."""

    kind = "process"

    def __init__(self, scrub_env_names: Collection[str] = ()) -> None:
        self.scrub_env_names = tuple(scrub_env_names)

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
    ) -> Path:
        del (
            request,
            repo_root,
            execution_id,
            service_id,
            on_container_created,
            on_cleanup_failed,
        )
        return worktree

    def reconcile(
        self, executions: Sequence[object], *, service_id: str
    ) -> RuntimeReconciliation:
        del service_id
        errors: dict[str, str] = {}
        for execution in executions:
            execution_id = getattr(execution, "execution_id", None)
            runtime_kind = getattr(execution, "runtime_kind", None)
            state = getattr(execution, "state", None)
            cleanup_pending = bool(getattr(execution, "cleanup_pending", False))
            if getattr(execution, "container_id", None) or getattr(
                execution, "container_name", None
            ):
                if isinstance(execution_id, str):
                    errors[execution_id] = (
                        "persisted container requires Docker runtime reconciliation"
                    )
            elif (
                isinstance(execution_id, str)
                and runtime_kind == "docker"
                and (state == "running" or cleanup_pending)
            ):
                errors[execution_id] = (
                    "Docker execution requires Docker runtime reconciliation"
                )
            elif (
                isinstance(execution_id, str)
                and (state == "running" or cleanup_pending)
            ):
                errors[execution_id] = (
                    "process cleanup cannot be confirmed after service restart"
                )
        return RuntimeReconciliation(frozenset(), errors)

    def run(
        self, session: object, request: ExecutionRequest, *, runner: Runner
    ) -> RuntimeResult:
        if not isinstance(session, Path):
            raise TypeError("ProcessRuntime requires a worktree path session")
        worker = runner.run(request.prompt, cwd=session)
        tests = run_tests(
            list(request.test_command),
            cwd=session,
            timeout=request.test_timeout_s,
            scrub_env_names=self.scrub_env_names,
        )
        return RuntimeResult(worker=worker, tests=tests)

    def terminate(self, session: object) -> None:
        del session

    def cleanup(self, session: object) -> None:
        del session
