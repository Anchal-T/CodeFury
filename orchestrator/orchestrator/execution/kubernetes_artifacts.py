"""Parse artifacts collected from a Kubernetes worker PVC."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from orchestrator.execution.docker_runtime import DockerRuntime
from orchestrator.execution.kubernetes_client import KubernetesError
from orchestrator.execution.runner import RunnerResult
from orchestrator.execution.tests_runner import TestResult

_FULL_SHA_RE = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")
_RESULT_FILENAME = "codefury-result.json"
_BUNDLE_FILENAME = "codefury-result.bundle"


class KubernetesArtifactsError(KubernetesError):
    """Raised when collected Kubernetes artifacts are missing or invalid."""


@dataclass(frozen=True)
class CollectedArtifacts:
    """Validated worker/test results parsed from a collected output dir."""

    worker: RunnerResult
    tests: TestResult
    bundle_path: Path | None
    transfer_sha: str | None
    blocked_marker: bool


def find_result(output_dir: Path) -> Path:
    """Locate the single ``codefury-result.json`` under ``output_dir``."""
    direct = output_dir / _RESULT_FILENAME
    if direct.is_file():
        return direct
    matches: list[Path] = []
    if output_dir.is_dir():
        matches = sorted(output_dir.rglob(_RESULT_FILENAME))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise KubernetesArtifactsError(
            f"no {_RESULT_FILENAME} found under {output_dir}"
        )
    raise KubernetesArtifactsError(
        f"ambiguous {_RESULT_FILENAME} files under {output_dir}: "
        f"{[str(match) for match in matches]}"
    )


def parse_collected(output_dir: Path) -> CollectedArtifacts:
    """Validate the result payload and any transfer bundle in ``output_dir``."""
    result_path = find_result(output_dir)
    artifact_dir = result_path.parent
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise KubernetesArtifactsError(
            f"invalid collected result {result_path}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise KubernetesArtifactsError("collected result must be a JSON object")
    try:
        worker = DockerRuntime._worker_result(payload["worker"])
        tests = DockerRuntime._test_result(payload["tests"])
        transfer_sha = payload["transfer_sha"]
        blocked_marker = payload["blocked_marker"]
    except (KeyError, TypeError, ValueError) as exc:
        raise KubernetesArtifactsError(
            f"invalid collected result {result_path}: {exc}"
        ) from exc
    if not isinstance(blocked_marker, bool):
        raise KubernetesArtifactsError("blocked_marker must be a boolean")
    if transfer_sha is not None and (
        not isinstance(transfer_sha, str) or not _FULL_SHA_RE.fullmatch(transfer_sha)
    ):
        raise KubernetesArtifactsError("collected result has an invalid transfer SHA")
    bundle_candidate = artifact_dir / _BUNDLE_FILENAME
    bundle_path: Path | None = None
    if transfer_sha is not None:
        if not bundle_candidate.is_file() or bundle_candidate.stat().st_size == 0:
            raise KubernetesArtifactsError(
                f"transfer bundle missing or empty: {bundle_candidate}"
            )
        bundle_path = bundle_candidate
    elif bundle_candidate.exists():
        raise KubernetesArtifactsError(
            f"transfer bundle present without a transfer SHA: {bundle_candidate}"
        )
    return CollectedArtifacts(
        worker=worker,
        tests=tests,
        bundle_path=bundle_path,
        transfer_sha=transfer_sha,
        blocked_marker=blocked_marker,
    )
