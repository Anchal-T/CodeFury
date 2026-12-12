"""FastAPI Worker Service that runs the existing LocalExecutor out of process."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel

from orchestrator import telemetry
from orchestrator.config import load_config
from orchestrator.execution.base_git_bundle import (
    has_git_commit,
    import_base_git_bundle,
)
from orchestrator.execution.execution_store import ExecutionStore
from orchestrator.execution.executor import (
    ExecutionConflictError,
    ExecutionHandle,
    ExecutionNotFoundError,
    ExecutionOutcomeUnknownError,
    ExecutionRequestError,
)
from orchestrator.execution.git_bundle import GitBundleError, create_git_bundle
from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.runner import build_runner
from orchestrator.execution.runtime_factory import build_runtime
from orchestrator.execution.s3_artifacts import S3Artifacts
from orchestrator.execution.serialization import (
    execution_request_from_json,
    execution_result_to_json,
)
from orchestrator.execution.worktree_manager import WorktreeManager, find_repo_root


class ReviewRequest(BaseModel):
    task_id: str
    attempt: int
    retry: bool = False


class _WorkerService:
    def __init__(
        self,
        executor: LocalExecutor,
        worktrees: WorktreeManager,
        *,
        service_id: str,
        supported_runtimes: Sequence[str],
        capacity_slots: int,
    ) -> None:
        self.executor = executor
        self.worktrees = worktrees
        self.service_id = service_id
        self.supported_runtimes = tuple(supported_runtimes)
        self.capacity_slots = capacity_slots
        self._lock = Lock()
        self._base_lock = Lock()
        self._requests: dict[str, Any] = {}
        self._bundles: dict[str, bytes] = {}

    def submit(
        self,
        payload: dict[str, Any],
        *,
        expected_service_id: str | None = None,
    ) -> ExecutionHandle:
        if expected_service_id != self.service_id:
            raise HTTPException(
                status_code=409,
                detail="Worker Service identity does not match the expected service",
            )
        try:
            request = execution_request_from_json(payload)
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if request.repo_id != self.executor.repo_id:
            raise HTTPException(status_code=422, detail="unknown repository ID")
        if not self.base_present(request.base_sha, expected_service_id=self.service_id):
            raise HTTPException(
                status_code=409,
                detail=f"base commit {request.base_sha} is not synchronized",
            )
        try:
            handle = self.executor.submit(request)
        except ExecutionRequestError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ExecutionConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        with self._lock:
            self._requests[handle.execution_id] = request
        return handle

    def base_present(
        self, base_sha: str, *, expected_service_id: str | None = None
    ) -> bool:
        try:
            with self._base_lock:
                self._require_service_identity(expected_service_id)
                return has_git_commit(self.worktrees.repo_root, base_sha)
        except GitBundleError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    def import_base(
        self,
        base_sha: str,
        bundle: bytes,
        *,
        expected_service_id: str | None = None,
    ) -> None:
        try:
            with self._base_lock:
                self._require_service_identity(expected_service_id)
                import_base_git_bundle(self.worktrees.repo_root, bundle, base_sha)
        except GitBundleError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    def _require_service_identity(self, expected_service_id: str | None) -> None:
        if expected_service_id != self.service_id:
            raise HTTPException(
                status_code=409,
                detail="Worker Service identity does not match the expected service",
            )

    def request_for(self, execution_id: str):
        try:
            return self.executor.request_for(ExecutionHandle(execution_id))
        except ExecutionNotFoundError as exc:
            raise HTTPException(status_code=404, detail="execution not found") from exc

    def resolve_review(
        self,
        payload: ReviewRequest,
        *,
        expected_service_id: str | None = None,
    ) -> None:
        if expected_service_id != self.service_id:
            raise HTTPException(
                status_code=409,
                detail="Worker Service identity does not match the expected service",
            )
        try:
            self.executor.resolve_review(
                payload.task_id,
                payload.attempt,
                payload.retry,
                require_existing=True,
            )
        except ExecutionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    def result_for(self, execution_id: str, *, verify_shared: bool = True):
        handle = ExecutionHandle(execution_id)
        try:
            state = self.executor.status(handle)
            if state in ("queued", "running"):
                raise HTTPException(status_code=409, detail="execution is not complete")
            result = self.executor.wait(handle)
            if verify_shared and self.executor.shared_artifacts is not None:
                try:
                    return self.executor.durable_artifacts(handle)[0]
                except (RuntimeError, OSError, ValueError) as exc:
                    raise HTTPException(status_code=503, detail="unavailable shared result") from exc
            return result
        except ExecutionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ExecutionOutcomeUnknownError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    def bundle_for(self, execution_id: str) -> bytes | None:
        result = self.result_for(execution_id, verify_shared=False)
        request = self.request_for(execution_id)
        if result.commit_sha is None or result.diff_ref is None:
            raise HTTPException(
                status_code=404, detail="execution has no commit bundle"
            )
        if result.commit_sha.lower() == request.base_sha.lower():
            return None
        try:
            durable = self.executor.durable_artifacts(ExecutionHandle(execution_id))
        except (RuntimeError, OSError, ValueError) as exc:
            raise HTTPException(
                status_code=500, detail=f"invalid durable artifacts: {exc}"
            ) from exc
        if durable is not None:
            _stored_result, bundle = durable
            if bundle is None:
                raise HTTPException(
                    status_code=409, detail="durable worker bundle is missing"
                )
            return bundle
        with self._lock:
            cached = self._bundles.get(execution_id)
        if cached is not None:
            return cached
        try:
            bundle = create_git_bundle(
                self.worktrees.repo_root,
                result.diff_ref,
                request.base_sha,
                result.commit_sha,
            )
        except GitBundleError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if bundle is None:
            raise HTTPException(status_code=409, detail="worker commit bundle is empty")
        with self._lock:
            self._bundles[execution_id] = bundle
        return bundle


def create_app(
    executor: LocalExecutor,
    worktrees: WorktreeManager,
    *,
    service_id: str | None = None,
    supported_runtimes: Sequence[str] | None = None,
    capacity_slots: int | None = None,
) -> FastAPI:
    """Build the Worker Service app around a service-owned LocalExecutor."""
    runtime_name = type(executor.runtime).__name__.removesuffix("Runtime").lower()
    service = _WorkerService(
        executor,
        worktrees,
        service_id=service_id if service_id is not None else executor.service_id,
        supported_runtimes=(
            supported_runtimes
            if supported_runtimes is not None
            else (runtime_name or "process",)
        ),
        capacity_slots=(
            capacity_slots if capacity_slots is not None else executor.max_workers
        ),
    )
    app = FastAPI(title="CodeFury Worker Service", version="0.1.0")
    app.state.worker_service = service

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service_id": service.service_id,
            "supported_runtimes": list(service.supported_runtimes),
            "capacity_slots": service.capacity_slots,
            "active_executions": executor.active_executions,
        }

    @app.get("/bases/{base_sha}")
    def base_status(
        base_sha: str,
        expected_service_id: str | None = Header(
            default=None, alias="X-CodeFury-Service-ID"
        ),
    ) -> dict[str, bool]:
        return {
            "present": service.base_present(
                base_sha, expected_service_id=expected_service_id
            )
        }

    @app.put("/bases/{base_sha}", status_code=204)
    async def upload_base(
        base_sha: str,
        request: Request,
        expected_service_id: str | None = Header(
            default=None, alias="X-CodeFury-Service-ID"
        ),
    ) -> Response:
        service._require_service_identity(expected_service_id)
        bundle = await request.body()
        service.import_base(base_sha, bundle, expected_service_id=expected_service_id)
        return Response(status_code=204)

    @app.post("/executions", status_code=202)
    def submit_execution(
        payload: dict[str, Any],
        traceparent: str | None = Header(default=None),
        expected_service_id: str | None = Header(
            default=None, alias="X-CodeFury-Service-ID"
        ),
    ) -> dict[str, str]:
        with telemetry.span("worker.accept", traceparent=traceparent):
            handle = service.submit(payload, expected_service_id=expected_service_id)
        try:
            state = executor.status(handle)
        except ExecutionOutcomeUnknownError:
            # Preserve the accepted handle; subsequent status requests report 503.
            state = "running"
        return {"execution_id": handle.execution_id, "state": state}

    @app.get("/executions/{execution_id}")
    def execution_status(execution_id: str) -> dict[str, str]:
        try:
            state = executor.status(ExecutionHandle(execution_id))
        except ExecutionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ExecutionOutcomeUnknownError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"execution_id": execution_id, "state": state}

    @app.get("/executions/{execution_id}/result")
    def execution_result(execution_id: str) -> dict[str, Any]:
        return execution_result_to_json(service.result_for(execution_id))

    @app.get("/executions/{execution_id}/bundle")
    def execution_bundle(execution_id: str) -> Response:
        bundle = service.bundle_for(execution_id)
        if bundle is None:
            return Response(status_code=204)
        return Response(content=bundle, media_type="application/vnd.git.bundle")

    @app.post("/executions/{execution_id}/cancel")
    def cancel_execution(execution_id: str) -> dict[str, bool]:
        handle = ExecutionHandle(execution_id)
        try:
            executor.status(handle)
            cancelled = executor.cancel(handle)
        except ExecutionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ExecutionOutcomeUnknownError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"cancelled": cancelled}

    @app.post("/reviews", status_code=204)
    def resolve_review(
        payload: ReviewRequest,
        expected_service_id: str | None = Header(
            default=None, alias="X-CodeFury-Service-ID"
        ),
    ) -> Response:
        service.resolve_review(payload, expected_service_id=expected_service_id)
        return Response(status_code=204)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the local-only CodeFury Worker Service"
    )
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument(
        "--repo-id",
        required=True,
        help="Repository ID expected in ExecutionRequest (usually the orchestrator repo path).",
    )
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    import uvicorn

    repo_root = find_repo_root(args.repo_root)
    config = load_config(args.config)
    config_base = args.config.resolve().parent
    worktrees = WorktreeManager(repo_root, config_base / config.paths.workspaces)
    runner = build_runner(config.execution)
    execution_store = ExecutionStore(config_base / config.paths.execution_db)
    telemetry.start("worker")
    try:
        executor = LocalExecutor(
            worktrees=worktrees,
            runner=runner,
            runtime=build_runtime(config.execution, runner=runner),
            repo_id=args.repo_id,
            worker_timeout_s=config.execution.worker_timeout_s,
            max_workers=config.concurrency.max_workers,
            execution_store=execution_store,
            shared_artifacts=S3Artifacts.configured(execution_store.service_id),
        )
        try:
            uvicorn.run(
                create_app(
                    executor,
                    worktrees,
                    service_id=execution_store.service_id,
                    supported_runtimes=[config.execution.runtime],
                    capacity_slots=config.concurrency.max_workers,
                ),
                host="127.0.0.1",
                port=args.port,
                log_level="info",
            )
        finally:
            executor.shutdown()
    finally:
        execution_store.close()
        telemetry.stop()


if __name__ == "__main__":
    main()
