"""Execution environment lifecycle shared by process and container runtimes."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from orchestrator.execution.s3_artifacts import S3Artifacts

from orchestrator.execution.executor import ExecutionRequest
from orchestrator.execution.runner import Runner, RunnerResult
from orchestrator.execution.tests_runner import TestResult


@dataclass(frozen=True)
class RuntimeReconciliation:
    cleaned_execution_ids: frozenset[str]
    cleanup_errors: dict[str, str]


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

    kind: str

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
    ) -> object: ...

    def reconcile(
        self, executions: Sequence[object], *, service_id: str
    ) -> RuntimeReconciliation: ...

    def run(
        self, session: object, request: ExecutionRequest, *, runner: Runner
    ) -> RuntimeResult: ...

    def terminate(self, session: object) -> None: ...

    def cleanup(self, session: object) -> None: ...


@runtime_checkable
class SharedArtifactRuntime(Protocol):
    """Runtime capability for staged results and deferred remote cleanup."""

    def configure_artifacts(self, artifacts: S3Artifacts) -> None: ...

    def release_staging(self, session: object) -> None: ...

    def cleanup_published(self, record: object, service_id: str) -> None: ...
