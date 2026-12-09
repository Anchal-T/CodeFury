"""Host-process runtime preserving the existing local execution behavior."""

from __future__ import annotations

from pathlib import Path

from orchestrator.execution.executor import ExecutionRequest
from orchestrator.execution.runner import Runner
from orchestrator.execution.runtime import RuntimeResult
from orchestrator.execution.tests_runner import run_tests


class ProcessRuntime:
    """Run the agent and tests directly in the service-owned worktree."""

    def prepare(
        self, request: ExecutionRequest, *, repo_root: Path, worktree: Path
    ) -> Path:
        del request, repo_root
        return worktree

    def run(
        self, session: object, request: ExecutionRequest, *, runner: Runner
    ) -> RuntimeResult:
        if not isinstance(session, Path):
            raise TypeError("ProcessRuntime requires a worktree path session")
        worker = runner.run(request.prompt, cwd=session)
        tests = run_tests(
            list(request.test_command), cwd=session, timeout=request.test_timeout_s
        )
        return RuntimeResult(worker=worker, tests=tests)

    def terminate(self, session: object) -> None:
        del session

    def cleanup(self, session: object) -> None:
        del session
