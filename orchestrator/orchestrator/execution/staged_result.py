"""Read an untrusted, single-PUT supervisor result; never execute its contents."""

from __future__ import annotations

import hashlib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from orchestrator.execution.artifacts import ArtifactError
from orchestrator.execution.execution_store_models import canonical_request
from orchestrator.execution.executor import ExecutionRequest
from orchestrator.execution.runner import RunnerResult
from orchestrator.execution.runtime import RuntimeResult
from orchestrator.execution.tests_runner import TestResult


class _Command(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_s: float = Field(ge=0)


class _Tests(_Command):
    passed: bool
    output: str


class _Output(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    execution_id: str
    request_hash: str
    worker: _Command
    tests: _Tests
    transfer_sha: str | None = Field(pattern=r"^(?:[a-f0-9]{40}|[a-f0-9]{64})$")
    blocked_marker: bool


def decode_staged(
    data: bytes | None, execution_id: str, request: ExecutionRequest, scratch: Path
) -> RuntimeResult:
    if data is None:
        raise ArtifactError("no staged output; worker may have stopped before upload")
    body = data[32:]
    if hashlib.sha256(body).digest() != data[:32]:
        raise ArtifactError("invalid staged checksum")
    header, sep, bundle = body.partition(b"\n")
    try:
        output = _Output.model_validate_json(header)
    except ValueError:
        raise ArtifactError("invalid staged result") from None
    if (
        output.execution_id != execution_id
        or output.request_hash != canonical_request(request)[1]
    ):
        raise ArtifactError("staged execution identity mismatch")
    if not sep or bool(bundle) != (output.transfer_sha is not None):
        raise ArtifactError("staged bundle and revision disagree")
    tests = output.tests
    passed = not tests.timed_out and tests.returncode in (0, 5)
    if tests.passed != passed or tests.output != (tests.stdout + tests.stderr).strip():
        raise ArtifactError("inconsistent staged test result")
    path = None
    if bundle:
        path = scratch / "result.bundle"
        path.write_bytes(bundle)
    # LocalExecutor still verifies the Git objects and exact parent before import.
    return RuntimeResult(
        worker=RunnerResult(**output.worker.model_dump()),
        tests=TestResult(passed, tests.output, tests.timed_out, tests.returncode),
        bundle_path=path,
        transfer_sha=output.transfer_sha,
        blocked_marker=output.blocked_marker,
    )
