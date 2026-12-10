"""Ownership-checked cleanup for Worker Service Docker containers."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from orchestrator.execution.docker_cli import DockerRuntimeError, run_docker
from orchestrator.execution.runtime import RuntimeReconciliation

_MANAGED_LABEL = "io.codefury.managed"
_SERVICE_LABEL = "io.codefury.service_id"
_EXECUTION_LABEL = "io.codefury.execution_id"


def reconcile_service_containers(
    docker_binary: str, executions: Sequence[object], *, service_id: str
) -> RuntimeReconciliation:
    """Remove only containers carrying this service's exact ownership labels."""
    known: dict[str, str] = {}
    records_by_id: dict[str, object] = {}
    for execution in executions:
        execution_id = getattr(execution, "execution_id", None)
        if isinstance(execution_id, str):
            records_by_id[execution_id] = execution
        for identifier in (
            getattr(execution, "container_id", None),
            getattr(execution, "container_name", None),
        ):
            if (
                isinstance(identifier, str)
                and identifier
                and isinstance(execution_id, str)
            ):
                known[identifier] = execution_id

    listing = run_docker(
        docker_binary,
        [
            "container",
            "ls",
            "--all",
            "--no-trunc",
            "--quiet",
            "--filter",
            f"label={_MANAGED_LABEL}=true",
            "--filter",
            f"label={_SERVICE_LABEL}={service_id}",
        ],
        check=False,
        timeout=30.0,
    )
    if listing.returncode != 0:
        raise DockerRuntimeError(
            f"could not list Worker Service containers: {listing.stderr.strip()}"
        )

    owned: dict[str, str | None] = {}
    errors: dict[str, str] = {}
    for container_id in listing.stdout.split():
        try:
            labels = _inspect_labels(docker_binary, container_id)
        except DockerRuntimeError as exc:
            execution_id = known.get(container_id)
            if execution_id is None:
                raise
            errors[execution_id] = str(exc)
            continue
        if not _is_owned(labels, service_id):
            continue
        execution_id = labels.get(_EXECUTION_LABEL)
        expected_execution_id = known.get(container_id)
        if expected_execution_id is not None and execution_id != expected_execution_id:
            errors[expected_execution_id] = (
                "saved container identifier resolves to a different execution label"
            )
            continue
        if isinstance(execution_id, str):
            record = records_by_id.get(execution_id)
            if record is not None and not _labels_match_record(labels, record):
                errors[execution_id] = (
                    "container task/attempt labels do not match its durable execution"
                )
                continue
            owned[container_id] = execution_id

    for identifier, execution_id in known.items():
        if (
            identifier in owned
            or execution_id in errors
        ):
            continue
        try:
            labels = _inspect_labels(docker_binary, identifier)
        except DockerRuntimeError as exc:
            if _is_missing_container(exc):
                continue
            errors[execution_id] = str(exc)
            continue
        if not _is_owned(labels, service_id):
            errors[execution_id] = (
                "saved container has different ownership labels; refusing cleanup"
            )
            continue
        owner = labels.get(_EXECUTION_LABEL)
        record = records_by_id.get(execution_id)
        if owner != execution_id or record is None:
            errors[execution_id] = (
                "saved container labels do not match its durable execution"
            )
            continue
        if not _labels_match_record(labels, record):
            errors[execution_id] = (
                "container task/attempt labels do not match its durable execution"
            )
            continue
        if execution_id not in owned.values():
            owned[identifier] = execution_id

    cleaned: set[str] = set()
    for container_id, label_execution_id in owned.items():
        try:
            _stop_and_remove(docker_binary, container_id)
        except DockerRuntimeError as exc:
            execution_id = label_execution_id or known.get(container_id)
            if execution_id is None:
                raise
            errors[execution_id] = str(exc)
        else:
            if label_execution_id:
                cleaned.add(label_execution_id)

    # Docker starts only after its create callback persists identity. If a
    # Docker execution has no matching labeled container and no cleanup error,
    # there is nothing left to clean, including a crash during creation before
    # identity persistence. Process executions are filtered by the manager.
    for execution_id, record in records_by_id.items():
        if (
            getattr(record, "runtime_kind", None) == "docker"
            and execution_id not in errors
            and execution_id not in owned.values()
        ):
            cleaned.add(execution_id)

    return RuntimeReconciliation(frozenset(cleaned), errors)


def _is_missing_container(error: DockerRuntimeError) -> bool:
    detail = str(error).lower()
    return "no such container" in detail or "no such object" in detail


def _inspect_labels(docker_binary: str, container_id: str) -> dict[str, Any]:
    inspected = run_docker(
        docker_binary,
        ["inspect", "--format", "{{json .Config.Labels}}", container_id],
        check=False,
        timeout=15.0,
    )
    if inspected.returncode != 0:
        detail = inspected.stderr.strip() or inspected.stdout.strip()
        raise DockerRuntimeError(
            f"could not inspect container {container_id}: {detail}"
        )
    try:
        labels = json.loads(inspected.stdout)
    except (ValueError, TypeError) as exc:
        raise DockerRuntimeError(
            f"Docker returned invalid labels for container {container_id}"
        ) from exc
    return labels if isinstance(labels, dict) else {}


def remove_owned_container_by_name(
    docker_binary: str,
    name: str,
    *,
    service_id: str,
    execution_id: str,
    task_id: str,
    attempt: int,
) -> None:
    """Remove a create-timeout container only after verifying every owner label."""
    try:
        labels = _inspect_labels(docker_binary, name)
    except DockerRuntimeError as exc:
        if _is_missing_container(exc):
            return
        raise
    if not _is_owned(labels, service_id):
        raise DockerRuntimeError("container name is not owned by this Worker Service")
    expected = {
        _EXECUTION_LABEL: execution_id,
        "io.codefury.task_id": task_id,
        "io.codefury.attempt": str(attempt),
    }
    if any(labels.get(key) != value for key, value in expected.items()):
        raise DockerRuntimeError(
            "container labels do not match the submitted execution"
        )
    _stop_and_remove(docker_binary, name)


def _is_owned(labels: dict[str, Any], service_id: str) -> bool:
    attempt = labels.get("io.codefury.attempt")
    return (
        labels.get(_MANAGED_LABEL) == "true"
        and labels.get(_SERVICE_LABEL) == service_id
        and isinstance(labels.get(_EXECUTION_LABEL), str)
        and bool(labels.get(_EXECUTION_LABEL))
        and isinstance(labels.get("io.codefury.task_id"), str)
        and isinstance(attempt, str)
        and attempt.isdigit()
        and int(attempt) > 0
    )


def _labels_match_record(labels: dict[str, Any], record: object) -> bool:
    request = getattr(record, "request", None)
    if request is None:
        return False
    return (
        labels.get(_EXECUTION_LABEL) == getattr(record, "execution_id", None)
        and labels.get("io.codefury.task_id") == getattr(request, "task_id", None)
        and labels.get("io.codefury.attempt") == str(getattr(request, "attempt", ""))
    )


def _stop_and_remove(docker_binary: str, container_id: str) -> None:
    inspected = run_docker(
        docker_binary,
        ["inspect", "--format", "{{.State.Running}}", container_id],
        check=False,
        timeout=15.0,
    )
    if inspected.returncode != 0:
        detail = inspected.stderr.strip() or inspected.stdout.strip()
        if "no such container" in detail.lower() or "no such object" in detail.lower():
            return
        raise DockerRuntimeError(
            f"could not inspect container state {container_id}: {detail}"
        )
    if inspected.stdout.strip().lower() == "true":
        stopped = run_docker(
            docker_binary,
            ["stop", "--time", "2", container_id],
            check=False,
            timeout=15.0,
        )
        if (
            stopped.returncode != 0
            and "no such container" not in stopped.stderr.lower()
        ):
            raise DockerRuntimeError(
                f"could not stop container {container_id}: {stopped.stderr.strip()}"
            )
    removed = run_docker(
        docker_binary,
        ["rm", "--force", container_id],
        check=False,
        timeout=30.0,
    )
    if removed.returncode != 0 and "no such container" not in removed.stderr.lower():
        raise DockerRuntimeError(
            f"could not remove container {container_id}: {removed.stderr.strip()}"
        )
