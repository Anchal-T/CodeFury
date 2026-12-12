"""HTTP-backed Executor client for a separate Worker Service process."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from threading import Lock
from typing import Any, Self

import httpx

from orchestrator import telemetry
from orchestrator.config_models import (
    WorkerEndpointCredentials,
    validate_worker_endpoint,
)
from orchestrator.execution.base_git_bundle import create_base_git_bundle
from orchestrator.execution.executor import (
    ExecutionConflictError,
    ExecutionHandle,
    ExecutionNotFoundError,
    ExecutionOutcomeUnknownError,
    ExecutionRequest,
    ExecutionRequestError,
    ExecutionResult,
    ExecutionState,
)
from orchestrator.execution.git_bundle import GitBundleError, import_git_bundle
from orchestrator.execution.redaction import redact_secrets
from orchestrator.execution.serialization import (
    execution_request_to_json,
    execution_result_from_json,
)
from orchestrator.execution.worktree_manager import WorktreeManager

_TERMINAL_STATES = {"succeeded", "failed", "timed_out", "cancelled"}
_FULL_SHA_RE = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")


class RemoteExecutionError(RuntimeError):
    """Raised when the Worker Service returns an unexpected response."""


class RemoteTransportError(RemoteExecutionError):
    """Raised after the configured retries for a transient HTTP failure."""


class RemoteExecutor:
    """Preserve the Executor API while submitting and polling over HTTP."""

    def __init__(
        self,
        *,
        base_url: str,
        worktrees: WorktreeManager,
        repo_id: str,
        worker_timeout_s: float,
        request_timeout_s: float = 10.0,
        poll_interval_s: float = 0.25,
        max_request_attempts: int = 3,
        connection_recovery_deadline_s: float = 60.0,
        max_backoff_s: float = 5.0,
        client: httpx.Client | None = None,
        credentials: WorkerEndpointCredentials | None = None,
    ) -> None:
        endpoint = validate_worker_endpoint(base_url, label="RemoteExecutor base_url")
        self._credentials = credentials or WorkerEndpointCredentials()
        cleaned_token = self._credentials.token_for(endpoint)
        if client is not None and endpoint.requires_authentication:
            raise ValueError(
                "pre-built HTTP clients are only supported for loopback "
                "endpoints; pass credentials so token handling and TLS "
                "verification stay managed by WorkerEndpointCredentials"
            )
        if (
            not math.isfinite(request_timeout_s)
            or not math.isfinite(poll_interval_s)
            or not math.isfinite(connection_recovery_deadline_s)
            or not math.isfinite(max_backoff_s)
            or request_timeout_s <= 0
            or poll_interval_s <= 0
            or connection_recovery_deadline_s <= 0
            or max_backoff_s <= 0
        ):
            raise ValueError("remote timeouts and backoff settings must be positive")
        if max_request_attempts < 1:
            raise ValueError("max_request_attempts must be >= 1")
        self.base_url = base_url.rstrip("/")
        self.worktrees = worktrees
        self.repo_id = repo_id
        self.worker_timeout_s = worker_timeout_s
        self.poll_interval_s = poll_interval_s
        self.max_request_attempts = max_request_attempts
        self.connection_recovery_deadline_s = connection_recovery_deadline_s
        self.max_backoff_s = max_backoff_s
        self._auth_token = cleaned_token
        self._client = client or httpx.Client(
            base_url=self.base_url,
            timeout=request_timeout_s,
            verify=self._credentials.verify(),
        )
        self._owns_client = client is None
        self._lock = Lock()
        self._base_sync_lock = Lock()
        self._requests: dict[str, ExecutionRequest] = {}
        self._last_imported_tips: dict[str, str] = {}
        self._authorized_retries: dict[str, int] = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.shutdown()

    def submit(
        self,
        request: ExecutionRequest,
        *,
        expected_service_id: str | None = None,
    ) -> ExecutionHandle:
        normalized = self._normalize_request(request)
        if expected_service_id is None:
            expected_service_id = self._discover_service_id()
        elif (
            not isinstance(expected_service_id, str) or not expected_service_id.strip()
        ):
            raise ExecutionRequestError("expected_service_id must be a nonempty string")
        self._ensure_base(normalized.base_sha, expected_service_id)
        headers = {"X-CodeFury-Service-ID": expected_service_id, **telemetry.trace_headers()}
        try:
            response = self._request(
                "POST",
                "/executions",
                json=execution_request_to_json(normalized),
                headers=headers,
            )
        except RemoteTransportError as exc:
            raise ExecutionOutcomeUnknownError(
                None,
                "Worker Service submission may have been accepted, but its handle "
                "could not be recovered; retry only this exact request after reconnecting",
                request=normalized,
            ) from exc
        try:
            execution_id = response.json()["execution_id"]
        except (ValueError, KeyError, TypeError) as exc:
            raise ExecutionOutcomeUnknownError(
                None,
                "Worker Service may have accepted the submission but returned an "
                "invalid handle; retain the request and do not start another attempt",
                request=normalized,
            ) from exc
        if not isinstance(execution_id, str) or not execution_id:
            raise ExecutionOutcomeUnknownError(
                None,
                "Worker Service may have accepted the submission but returned an "
                "invalid execution ID; retain the request and do not start another attempt",
                request=normalized,
            )
        handle = ExecutionHandle(execution_id=execution_id)
        with self._lock:
            self._requests[execution_id] = normalized
        return handle

    def reattach(
        self,
        handle: ExecutionHandle,
        request: ExecutionRequest,
        *,
        retry_authorized: bool = False,
        previous_sha: str | None = None,
    ) -> None:
        """Restore request and reviewed-branch context for a known remote handle.

        This is intentionally local-only: it performs no HTTP request and is
        used after coordinator restart before polling a persisted remote ID.
        """
        if not isinstance(handle, ExecutionHandle) or not handle.execution_id:
            raise ExecutionRequestError("reattach requires a known execution handle")
        if not isinstance(retry_authorized, bool):
            raise TypeError("retry_authorized must be a boolean")
        if previous_sha is not None and not _FULL_SHA_RE.fullmatch(previous_sha):
            raise ExecutionRequestError("previous_sha must be a full Git commit ID")
        normalized = self._normalize_request(request)
        with self._lock:
            existing = self._requests.get(handle.execution_id)
            if existing is not None and existing != normalized:
                raise ExecutionConflictError(
                    "remote handle is already associated with a different request"
                )
            self._requests[handle.execution_id] = normalized
            if previous_sha is None:
                self._last_imported_tips.pop(normalized.task_id, None)
            else:
                self._last_imported_tips[normalized.task_id] = previous_sha
            if retry_authorized:
                self._authorized_retries[normalized.task_id] = normalized.attempt
            else:
                self._authorized_retries.pop(normalized.task_id, None)

    def status(self, handle: ExecutionHandle) -> ExecutionState:
        response = self._request("GET", f"/executions/{handle.execution_id}")
        try:
            payload = response.json()
            state = payload["state"]
        except (ValueError, KeyError, TypeError) as exc:
            raise RemoteExecutionError(
                "Worker Service returned an invalid status"
            ) from exc
        if state not in {"queued", "running", *_TERMINAL_STATES}:
            raise RemoteExecutionError(
                f"Worker Service returned unknown state: {state!r}"
            )
        return state

    def wait(self, handle: ExecutionHandle) -> ExecutionResult:
        with self._lock:
            request = self._requests.get(handle.execution_id)
        if request is None:
            raise ExecutionNotFoundError(
                f"execution {handle.execution_id} was not submitted by this RemoteExecutor"
            )

        outage_started: float | None = None
        backoff_s = min(self.poll_interval_s, self.max_backoff_s)

        def reconnect(exc: RemoteTransportError) -> None:
            nonlocal outage_started, backoff_s
            now = time.monotonic()
            if outage_started is None:
                outage_started = now
                backoff_s = min(self.poll_interval_s, self.max_backoff_s)
            remaining = self.connection_recovery_deadline_s - (now - outage_started)
            if remaining <= 0:
                raise ExecutionOutcomeUnknownError(
                    handle,
                    "Worker Service connection recovery deadline expired; "
                    f"execution outcome is unknown for {handle.execution_id}",
                    request=request,
                ) from exc
            time.sleep(min(backoff_s, remaining))
            backoff_s = min(
                max(backoff_s * 2, self.poll_interval_s), self.max_backoff_s
            )

        while True:
            try:
                state = self.status(handle)
                result = self._get_result(handle) if state in _TERMINAL_STATES else None
            except ExecutionNotFoundError as exc:
                raise ExecutionOutcomeUnknownError(
                    handle,
                    f"Worker Service no longer recognizes accepted execution "
                    f"{handle.execution_id}; retain this handle and do not resubmit",
                    request=request,
                ) from exc
            except RemoteTransportError as exc:
                reconnect(exc)
                continue

            if result is None:
                outage_started = None
                backoff_s = min(self.poll_interval_s, self.max_backoff_s)
                time.sleep(self.poll_interval_s)
                continue
            try:
                self._import_reviewed_commit(request, result)
            except RemoteTransportError as exc:
                reconnect(exc)
                continue
            return result

    def cancel(self, handle: ExecutionHandle) -> bool:
        try:
            response = self._request(
                "POST", f"/executions/{handle.execution_id}/cancel"
            )
        except RemoteTransportError as exc:
            with self._lock:
                request = self._requests.get(handle.execution_id)
            raise ExecutionOutcomeUnknownError(
                handle,
                "Worker Service could not confirm cancellation; retain this handle "
                "and reconcile its outcome before retrying",
                request=request,
            ) from exc
        try:
            return bool(response.json()["cancelled"])
        except (ValueError, KeyError, TypeError) as exc:
            raise RemoteExecutionError(
                "Worker Service returned an invalid cancel result"
            ) from exc

    def resolve_review(
        self,
        task_id: str,
        attempt: int,
        retry: bool = False,
        *,
        expected_service_id: str | None = None,
    ) -> None:
        if expected_service_id is None:
            expected_service_id = self._discover_service_id()
        if not isinstance(expected_service_id, str) or not expected_service_id.strip():
            raise RemoteExecutionError(
                "Worker Service returned an invalid health identity"
            )
        self._request(
            "POST",
            "/reviews",
            json={"task_id": task_id, "attempt": attempt, "retry": retry},
            headers={"X-CodeFury-Service-ID": expected_service_id},
        )
        with self._lock:
            if retry:
                self._authorized_retries[task_id] = attempt + 1
            else:
                self._authorized_retries.pop(task_id, None)

    def shutdown(self) -> None:
        if self._owns_client:
            self._client.close()

    def _discover_service_id(self) -> str:
        health = self._request("GET", "/health")
        try:
            service_id = health.json()["service_id"]
        except (ValueError, KeyError, TypeError) as exc:
            raise RemoteExecutionError(
                "Worker Service returned an invalid health identity"
            ) from exc
        if not isinstance(service_id, str) or not service_id.strip():
            raise RemoteExecutionError(
                "Worker Service returned an invalid health identity"
            )
        return service_id

    def _normalize_request(self, request: ExecutionRequest) -> ExecutionRequest:
        if not isinstance(request, ExecutionRequest):
            raise ExecutionRequestError("request must be an ExecutionRequest")
        if not _FULL_SHA_RE.fullmatch(request.base_sha):
            raise ExecutionRequestError("base_sha must be a full Git commit ID")
        if request.repo_id != self.repo_id:
            try:
                request_root = Path(request.repo_id).expanduser().resolve(strict=True)
                own_root = self.worktrees.repo_root.resolve(strict=True)
            except (OSError, RuntimeError):
                request_root = None
                own_root = None
            if request_root != own_root:
                raise ExecutionRequestError(
                    f"unknown repository ID: {request.repo_id!r}"
                )
        return replace(request, repo_id=self.repo_id)

    def _ensure_base(self, base_sha: str, expected_service_id: str) -> None:
        """Synchronize an exact base commit before submitting execution work."""
        with self._base_sync_lock:
            path = f"/bases/{base_sha}"
            headers = {"X-CodeFury-Service-ID": expected_service_id}
            response = self._request("GET", path, headers=headers)
            present = self._base_presence(response)
            if not present:
                bundle = create_base_git_bundle(self.worktrees.repo_root, base_sha)
                self._request(
                    "PUT",
                    path,
                    content=bundle,
                    content_type="application/vnd.git.bundle",
                    headers=headers,
                )
                response = self._request("GET", path, headers=headers)
                if not self._base_presence(response):
                    raise RemoteExecutionError(
                        f"Worker Service did not retain synchronized base {base_sha}"
                    )

    @staticmethod
    def _base_presence(response: httpx.Response) -> bool:
        try:
            payload = response.json()
            present = payload["present"]
        except (ValueError, KeyError, TypeError) as exc:
            raise RemoteExecutionError(
                "Worker Service returned an invalid base status"
            ) from exc
        if not isinstance(present, bool):
            raise RemoteExecutionError("Worker Service returned an invalid base status")
        return present

    def _get_result(self, handle: ExecutionHandle) -> ExecutionResult:
        response = self._request("GET", f"/executions/{handle.execution_id}/result")
        try:
            result = execution_result_from_json(response.json())
        except (ValueError, TypeError) as exc:
            raise RemoteExecutionError(
                "Worker Service returned an invalid result"
            ) from exc
        if result.execution_id != handle.execution_id:
            raise RemoteExecutionError(
                "Worker Service returned a result for another execution"
            )
        return result

    def _import_reviewed_commit(
        self, request: ExecutionRequest, result: ExecutionResult
    ) -> None:
        if result.commit_sha is None:
            return
        expected_branch = self.worktrees.branch_name(request.task_id)
        if result.diff_ref != expected_branch:
            raise GitBundleError(
                f"Worker Service returned unexpected branch {result.diff_ref!r}; "
                f"expected {expected_branch!r}"
            )
        bundle: bytes | None = None
        if result.commit_sha.lower() != request.base_sha.lower():
            response = self._request("GET", f"/executions/{result.execution_id}/bundle")
            if response.status_code == 204:
                raise GitBundleError(
                    "Worker Service omitted the bundle for a new commit"
                )
            bundle = response.content

        with self._lock:
            previous_sha = self._last_imported_tips.get(request.task_id)
            authorized_attempt = self._authorized_retries.get(request.task_id)
            if authorized_attempt != request.attempt:
                previous_sha = None
        import_git_bundle(
            self.worktrees.repo_root,
            bundle,
            branch=expected_branch,
            base_sha=request.base_sha,
            expected_sha=result.commit_sha,
            previous_sha=previous_sha,
        )
        with self._lock:
            self._last_imported_tips[request.task_id] = result.commit_sha
            if self._authorized_retries.get(request.task_id) == request.attempt:
                self._authorized_retries.pop(request.task_id, None)

    def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict | None = None,
        content: bytes | None = None,
        content_type: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        last_error: Exception | None = None
        had_transient_attempt = False
        for attempt in range(self.max_request_attempts):
            try:
                kwargs: dict[str, Any] = {}
                if json is not None:
                    kwargs["json"] = json
                if content is not None:
                    kwargs["content"] = content
                request_headers = dict(headers or {})
                if not any(
                    key.lower() == "authorization" for key in request_headers
                ):
                    request_headers.update(
                        self._credentials.authorization_headers(self._auth_token)
                    )
                if content_type is not None:
                    request_headers["Content-Type"] = content_type
                if request_headers:
                    kwargs["headers"] = request_headers
                response = self._client.request(method, path, **kwargs)
            except httpx.RequestError as exc:
                had_transient_attempt = True
                last_error = exc
                if attempt + 1 < self.max_request_attempts:
                    time.sleep(0.05 * (2**attempt))
                    continue
                break
            if response.status_code >= 500 and attempt + 1 < self.max_request_attempts:
                had_transient_attempt = True
                time.sleep(0.05 * (2**attempt))
                continue
            if response.is_success:
                return response
            try:
                detail = response.json().get("detail", response.text)
            except (ValueError, AttributeError):
                detail = response.text
            if response.status_code in {401, 403}:
                raise RemoteExecutionError(
                    redact_secrets(
                        f"Worker Service rejected credentials ({response.status_code}) "
                        f"for {method} {path}; check the configured service token"
                    )
                )
            message = redact_secrets(
                f"Worker Service {method} {path} failed ({response.status_code}): {detail}"
            )
            if (
                method.upper() == "POST"
                and path == "/executions"
                and had_transient_attempt
                and response.status_code in {409, 422}
            ):
                raise RemoteTransportError(
                    f"Worker Service execution POST outcome is uncertain after a "
                    f"transient attempt: {message}"
                ) from last_error
            if response.status_code == 404:
                raise ExecutionNotFoundError(message)
            if response.status_code == 409:
                raise ExecutionConflictError(message)
            if response.status_code == 422:
                raise ExecutionRequestError(message)
            if response.status_code >= 500:
                last_error = RemoteExecutionError(message)
                break
            raise RemoteExecutionError(message)

        raise RemoteTransportError(
            f"Worker Service {method} {path} unavailable after "
            f"{self.max_request_attempts} attempts: {last_error}"
        ) from last_error
