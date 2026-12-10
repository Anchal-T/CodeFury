"""Typed records and stable request hashing for durable executions."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from orchestrator.execution.executor import ExecutionRequest, ExecutionResult
from orchestrator.execution.serialization import (
    execution_request_to_json,
    execution_result_from_json,
)

TERMINAL_STATES = frozenset({"succeeded", "failed", "timed_out", "cancelled"})


@dataclass(frozen=True)
class StoredExecution:
    execution_id: str
    request: ExecutionRequest
    request_hash: str
    state: str
    allow_reuse: bool
    result: ExecutionResult | None
    artifact_path: Path | None
    container_id: str | None
    container_name: str | None
    runtime_kind: str | None
    cleanup_pending: bool
    created_at: str
    updated_at: str
    started_at: str | None
    completed_at: str | None


@dataclass(frozen=True)
class StoredReservation:
    repo_id: str
    workspace_key: str
    task_id: str
    active_execution_id: str | None
    authorized_attempt: int | None
    cleanup_pending: bool


def canonical_request(request: ExecutionRequest) -> tuple[str, str]:
    payload = json.dumps(
        execution_request_to_json(request),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return payload, hashlib.sha256(payload.encode("utf-8")).hexdigest()


def execution_from_row(row: sqlite3.Row) -> StoredExecution:
    result = (
        execution_result_from_json(json.loads(row["result_json"]))
        if row["result_json"]
        else None
    )
    from orchestrator.execution.serialization import execution_request_from_json

    return StoredExecution(
        execution_id=row["execution_id"],
        request=execution_request_from_json(json.loads(row["request_json"])),
        request_hash=row["request_hash"],
        state=row["state"],
        allow_reuse=bool(row["allow_reuse"]),
        result=result,
        artifact_path=Path(row["artifact_path"]) if row["artifact_path"] else None,
        container_id=row["container_id"],
        container_name=row["container_name"],
        runtime_kind=row["runtime_kind"],
        cleanup_pending=bool(row["cleanup_pending"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        started_at=row["started_at"],
        completed_at=row["completed_at"],
    )
