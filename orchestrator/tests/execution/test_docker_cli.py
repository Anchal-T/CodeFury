"""Docker CLI and artifact-transfer helper tests."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from orchestrator.execution import docker_cli
from orchestrator.execution.docker_cli import (
    DockerRuntimeError,
    collect_container_artifact,
    run_docker,
)


def test_run_docker_uses_argument_vector_and_returns_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], dict]] = []

    def fake_run(args: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        calls.append((args, kwargs))
        return subprocess.CompletedProcess(args, 0, "ok", "")

    monkeypatch.setattr(docker_cli.subprocess, "run", fake_run)
    result = run_docker("docker", ["version"], input_text="payload")

    assert result.stdout == "ok"
    assert calls[0][0] == ["docker", "version"]
    assert calls[0][1]["shell"] is False
    assert calls[0][1]["input"] == "payload"
    assert calls[0][1]["check"] is False


def test_run_docker_raises_on_command_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run(args: list[str], **_kwargs) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, 1, "", "denied")

    monkeypatch.setattr(docker_cli.subprocess, "run", fake_run)
    with pytest.raises(DockerRuntimeError, match="denied"):
        run_docker("docker", ["info"])


def test_collect_container_artifact_writes_stdout_to_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "artifact.bin"

    def fake_run(args: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        kwargs["stdout"].write(b"artifact data")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(docker_cli.subprocess, "run", fake_run)
    collect_container_artifact("docker", "container-id", "/tmp/file", destination)

    assert destination.read_bytes() == b"artifact data"


def test_collect_container_artifact_removes_partial_file_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "artifact.bin"
    destination.write_bytes(b"partial")

    def fake_run(args: list[str], **_kwargs) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, 1, "", "missing")

    monkeypatch.setattr(docker_cli.subprocess, "run", fake_run)
    with pytest.raises(DockerRuntimeError, match="missing"):
        collect_container_artifact("docker", "container-id", "/tmp/file", destination)

    assert not destination.exists()
