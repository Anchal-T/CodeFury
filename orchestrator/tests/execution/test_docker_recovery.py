"""Docker reconciliation removes only exact, durable Worker ownership."""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

from orchestrator.execution import docker_recovery
from orchestrator.execution.runtime import RuntimeReconciliation

SERVICE_ID = "service-123"


def _docker_labels(
    *, execution_id: str = "execution-1", task_id: str = "task-1", attempt: str = "1"
) -> dict[str, str]:
    return {
        "io.codefury.managed": "true",
        "io.codefury.service_id": SERVICE_ID,
        "io.codefury.execution_id": execution_id,
        "io.codefury.task_id": task_id,
        "io.codefury.attempt": attempt,
    }


def _record(*, execution_id: str = "execution-1", container_id: str = "owned-id"):
    return SimpleNamespace(
        execution_id=execution_id,
        request=SimpleNamespace(task_id="task-1", attempt=1),
        container_id=container_id,
        container_name=None,
    )


def test_reconcile_removes_exact_service_container_but_ignores_unrelated(
    monkeypatch,
) -> None:
    commands: list[list[str]] = []
    labels = {
        "owned-id": _docker_labels(),
        "unrelated-id": {
            **_docker_labels(execution_id="other-execution"),
            "io.codefury.service_id": "another-service",
        },
    }

    def fake_docker(_binary, args, **_kwargs):
        commands.append(args)
        if args[:3] == ["container", "ls", "--all"]:
            return subprocess.CompletedProcess(args, 0, "owned-id\nunrelated-id\n", "")
        if args[0] == "inspect" and args[1] == "--format":
            return subprocess.CompletedProcess(
                args, 0, json.dumps(labels[args[-1]]) + "\n", ""
            )
        if args[0] == "inspect":
            return subprocess.CompletedProcess(args, 0, "false\n", "")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(docker_recovery, "run_docker", fake_docker)
    result = docker_recovery.reconcile_service_containers(
        "docker", [_record()], service_id=SERVICE_ID
    )

    assert result == RuntimeReconciliation(frozenset({"execution-1"}), {})
    assert [command for command in commands if command[0] == "rm"] == [
        ["rm", "--force", "owned-id"]
    ]
    assert all(
        "unrelated-id" not in command for command in commands if command[0] == "rm"
    )


def test_reconcile_refuses_saved_container_with_different_execution_label(
    monkeypatch,
) -> None:
    commands: list[list[str]] = []
    labels = _docker_labels(execution_id="different-execution")

    def fake_docker(_binary, args, **_kwargs):
        commands.append(args)
        if args[:3] == ["container", "ls", "--all"]:
            return subprocess.CompletedProcess(args, 0, "owned-id\n", "")
        if args[0] == "inspect" and args[1] == "--format":
            return subprocess.CompletedProcess(args, 0, json.dumps(labels), "")
        raise AssertionError(f"unexpected destructive command: {args}")

    monkeypatch.setattr(docker_recovery, "run_docker", fake_docker)
    result = docker_recovery.reconcile_service_containers(
        "docker", [_record()], service_id=SERVICE_ID
    )

    assert result.cleaned_execution_ids == frozenset()
    assert "execution-1" in result.cleanup_errors
    assert "different execution label" in result.cleanup_errors["execution-1"]
    assert not any(command[0] in {"stop", "rm"} for command in commands)


def test_reconcile_removes_only_once_when_saved_aliases_match_listed_id(
    monkeypatch,
) -> None:
    commands: list[list[str]] = []

    def fake_docker(_binary, args, **_kwargs):
        commands.append(args)
        if args[:3] == ["container", "ls", "--all"]:
            return subprocess.CompletedProcess(args, 0, "short-id\n", "")
        if args[0] == "inspect" and args[1] == "--format":
            return subprocess.CompletedProcess(args, 0, json.dumps(_docker_labels()), "")
        return subprocess.CompletedProcess(args, 0, "false\n", "")

    monkeypatch.setattr(docker_recovery, "run_docker", fake_docker)
    record = _record()
    record.container_id = "full-id"
    record.container_name = "container-name"
    result = docker_recovery.reconcile_service_containers(
        "docker", [record], service_id=SERVICE_ID
    )

    assert result.cleaned_execution_ids == frozenset({"execution-1"})
    assert [command for command in commands if command[0] == "rm"] == [
        ["rm", "--force", "short-id"]
    ]
