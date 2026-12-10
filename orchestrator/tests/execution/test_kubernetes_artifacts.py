"""Unit tests for parsing Kubernetes-collected worker artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from orchestrator.execution.kubernetes_artifacts import (
    KubernetesArtifactsError,
    find_result,
    parse_collected,
)

_TRANSFER_SHA = "0123456789abcdef0123456789abcdef01234567"
_RESULT_NAME = "codefury-result.json"
_BUNDLE_NAME = "codefury-result.bundle"


def _payload(
    *,
    transfer_sha: str | None = _TRANSFER_SHA,
    blocked_marker: bool = False,
) -> dict[str, Any]:
    return {
        "worker": {
            "returncode": 0,
            "stdout": "worker ok",
            "stderr": "worker warn",
            "timed_out": False,
            "duration_s": 0.25,
        },
        "tests": {
            "passed": True,
            "output": "1 passed",
            "timed_out": False,
            "returncode": 0,
        },
        "transfer_sha": transfer_sha,
        "blocked_marker": blocked_marker,
    }


def _write_result(
    directory: Path,
    payload: dict[str, Any] | None = None,
    *,
    bundle: bool = True,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    result = directory / _RESULT_NAME
    result.write_text(
        json.dumps(_payload() if payload is None else payload), encoding="utf-8"
    )
    if bundle:
        (directory / _BUNDLE_NAME).write_bytes(b"fake-transfer-bundle")
    return result


def test_parse_collected_valid_result_and_bundle(tmp_path: Path) -> None:
    result = _write_result(tmp_path / "output")

    collected = parse_collected(tmp_path / "output")

    assert collected.worker.returncode == 0
    assert collected.worker.stdout == "worker ok"
    assert collected.worker.stderr == "worker warn"
    assert collected.worker.timed_out is False
    assert collected.worker.duration_s == 0.25
    assert collected.tests.passed is True
    assert collected.tests.output == "1 passed"
    assert collected.tests.timed_out is False
    assert collected.tests.returncode == 0
    assert collected.bundle_path == tmp_path / "output" / _BUNDLE_NAME
    assert collected.bundle_path == result.parent / _BUNDLE_NAME
    assert collected.transfer_sha == _TRANSFER_SHA
    assert collected.blocked_marker is False


def test_parse_collected_blocked_without_transfer(tmp_path: Path) -> None:
    _write_result(
        tmp_path / "output",
        _payload(transfer_sha=None, blocked_marker=True),
        bundle=False,
    )

    collected = parse_collected(tmp_path / "output")

    assert collected.bundle_path is None
    assert collected.transfer_sha is None
    assert collected.blocked_marker is True


def test_parse_collected_missing_result_raises(tmp_path: Path) -> None:
    (tmp_path / "output").mkdir()

    with pytest.raises(KubernetesArtifactsError, match="no codefury-result.json"):
        parse_collected(tmp_path / "output")


def test_parse_collected_invalid_transfer_sha_raises(tmp_path: Path) -> None:
    _write_result(tmp_path / "output", _payload(transfer_sha="not-a-sha"))

    with pytest.raises(KubernetesArtifactsError, match="invalid transfer SHA"):
        parse_collected(tmp_path / "output")


def test_parse_collected_sha_without_bundle_file_raises(tmp_path: Path) -> None:
    _write_result(tmp_path / "output", bundle=False)

    with pytest.raises(KubernetesArtifactsError, match="transfer bundle missing"):
        parse_collected(tmp_path / "output")


def test_parse_collected_bundle_without_sha_raises(tmp_path: Path) -> None:
    _write_result(tmp_path / "output", _payload(transfer_sha=None), bundle=True)

    with pytest.raises(
        KubernetesArtifactsError, match="without a transfer SHA"
    ):
        parse_collected(tmp_path / "output")


def test_find_result_direct_and_nested_exactly_one(tmp_path: Path) -> None:
    direct = _write_result(tmp_path / "direct", bundle=False)
    nested_dir = tmp_path / "root" / "nested" / "deeper"
    nested = _write_result(nested_dir, bundle=False)

    assert find_result(tmp_path / "direct") == direct
    assert find_result(tmp_path / "root") == nested


def test_find_result_zero_raises(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()

    with pytest.raises(KubernetesArtifactsError, match="no codefury-result.json"):
        find_result(tmp_path / "empty")
    with pytest.raises(KubernetesArtifactsError, match="no codefury-result.json"):
        find_result(tmp_path / "does-not-exist")


def test_find_result_multiple_nested_raises(tmp_path: Path) -> None:
    _write_result(tmp_path / "root" / "a", bundle=False)
    _write_result(tmp_path / "root" / "b", bundle=False)

    with pytest.raises(KubernetesArtifactsError, match="ambiguous"):
        find_result(tmp_path / "root")
