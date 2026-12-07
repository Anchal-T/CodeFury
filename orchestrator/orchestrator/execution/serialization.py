"""JSON conversion for the execution contract transported over HTTP."""

from __future__ import annotations

import json
from dataclasses import fields
from typing import Any

from pydantic import TypeAdapter

from orchestrator.execution.executor import ExecutionRequest, ExecutionResult

_REQUEST = TypeAdapter(ExecutionRequest)
_RESULT = TypeAdapter(ExecutionResult)
_RESULT_FIELDS = frozenset(field.name for field in fields(ExecutionResult))


def execution_request_to_json(request: ExecutionRequest) -> dict[str, Any]:
    return _REQUEST.dump_python(request, mode="json")


def execution_request_from_json(data: dict[str, Any]) -> ExecutionRequest:
    return _from_json(data, _REQUEST, "execution request")


def execution_result_to_json(result: ExecutionResult) -> dict[str, Any]:
    return _RESULT.dump_python(result, mode="json")


def execution_result_from_json(data: dict[str, Any]) -> ExecutionResult:
    if isinstance(data, dict) and data.keys() - _RESULT_FIELDS:
        raise ValueError("invalid execution result: unexpected fields")
    return _from_json(data, _RESULT, "execution result")


def _from_json(data: Any, adapter: TypeAdapter, name: str) -> Any:
    if not isinstance(data, dict):
        raise ValueError(f"{name} must be a JSON object")
    try:
        return adapter.validate_json(json.dumps(data, allow_nan=False), strict=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {name}: {exc}") from exc
