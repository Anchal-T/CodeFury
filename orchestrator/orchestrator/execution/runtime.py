"""Execution environment lifecycle shared by process and container runtimes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from orchestrator.execution.executor import ExecutionRequest
from orchestrator.execution.runner import Runner, RunnerResult
from orchestrator.execution.tests_runner import TestResult


@dataclass(frozen=True)
class RuntimeResult:
    """Worker/test outcomes plus an optional Git bundle from an isolated runtime."""

    worker: RunnerResult
    tests: TestResult
    bundle_path: Path | None = None
    transfer_sha: str | None = None
    blocked_marker: bool = False


class WorkerRuntime(Protocol):
    """Own the environment from preparation through cleanup for one execution."""

    def prepare(
        self, request: ExecutionRequest, *, repo_root: Path, worktree: Path
    ) -> object: ...

    def run(
        self, session: object, request: ExecutionRequest, *, runner: Runner
    ) -> RuntimeResult: ...

    def terminate(self, session: object) -> None: ...

    def cleanup(self, session: object) -> None: ...
