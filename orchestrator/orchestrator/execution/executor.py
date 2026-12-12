"""Execution transport types shared by local and future execution adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

TerminalState = Literal["succeeded", "failed", "timed_out", "cancelled"]
ExecutionState = Literal["queued", "running"] | TerminalState


@dataclass(frozen=True, slots=True)
class ResourceRequest:
    cpu_millicores: int | None = None
    memory_bytes: int | None = None


@dataclass(frozen=True, slots=True)
class ExecutionRequest:
    repo_id: str
    task_id: str
    attempt: int
    base_sha: str
    prompt: str
    test_command: tuple[str, ...]
    worker_timeout_s: float
    test_timeout_s: float
    commit_message: str
    resources: ResourceRequest | None = None


@dataclass(frozen=True, slots=True)
class ExecutionHandle:
    execution_id: str


class ExecutionOutcomeUnknownError(RuntimeError):
    """A remote request may have been accepted; never treat it as a failed report."""

    def __init__(
        self,
        handle: ExecutionHandle | None,
        message: str,
        *,
        request: ExecutionRequest | None = None,
    ) -> None:
        super().__init__(message)
        self.handle = handle
        self.execution_id = handle.execution_id if handle is not None else None
        self.request = request


class AdmissionPendingError(ExecutionOutcomeUnknownError):
    """The admission wait ended before assignment; preserve the durable intent."""


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    execution_id: str
    state: TerminalState
    worker_exit_code: int | None
    test_exit_code: int | None
    worker_timed_out: bool
    test_timed_out: bool
    worker_duration_s: float | None
    tests_passed: bool
    blocked_marker: bool
    stdout: str
    stderr: str
    test_output: str
    diff_ref: str | None
    commit_sha: str | None
    changed_files: tuple[str, ...] | None = None
    error: str | None = None


class ExecutionNotFoundError(LookupError):
    """Raised when an execution handle is not owned by this executor."""


class ExecutionRequestError(ValueError):
    """Raised when a request is invalid for an execution adapter."""


class ExecutionConflictError(RuntimeError):
    """Raised when an execution would collide with an owned or existing workspace."""


@runtime_checkable
class ContextRevisionProvider(Protocol):
    """Identify the base that will actually be checked out for this attempt."""

    def context_revision(self, request: ExecutionRequest) -> str: ...


@runtime_checkable
class RecoveryPlanner(Protocol):
    """Optional hints for ordering outstanding attempts under shared admission."""

    def recovery_hints(self, attempts: dict[str, int]) -> tuple[set[str], float]: ...


@runtime_checkable
class Executor(Protocol):
    def submit(self, request: ExecutionRequest) -> ExecutionHandle: ...
    def status(self, handle: ExecutionHandle) -> ExecutionState: ...
    def wait(self, handle: ExecutionHandle) -> ExecutionResult: ...
    def cancel(self, handle: ExecutionHandle) -> bool: ...
