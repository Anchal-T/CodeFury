"""FastAPI Worker Service that runs the existing LocalExecutor out of process."""

from __future__ import annotations

import argparse
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

from orchestrator.config import load_config
from orchestrator.execution.executor import (
    ExecutionConflictError,
    ExecutionHandle,
    ExecutionNotFoundError,
    ExecutionRequestError,
)
from orchestrator.execution.git_bundle import GitBundleError, create_git_bundle
from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.runner import build_runner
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
    def __init__(self, executor: LocalExecutor, worktrees: WorktreeManager) -> None:
        self.executor = executor
        self.worktrees = worktrees
        self._lock = Lock()
        self._requests: dict[str, Any] = {}
        self._bundles: dict[str, bytes] = {}

    def submit(self, payload: dict[str, Any]) -> ExecutionHandle:
        try:
            request = execution_request_from_json(payload)
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if request.repo_id != self.executor.repo_id:
            raise HTTPException(status_code=422, detail="unknown repository ID")
        try:
            handle = self.executor.submit(request)
        except ExecutionRequestError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ExecutionConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        with self._lock:
            self._requests[handle.execution_id] = request
        return handle

    def request_for(self, execution_id: str):
        with self._lock:
            request = self._requests.get(execution_id)
        if request is None:
            raise HTTPException(status_code=404, detail="execution not found")
        return request

    def result_for(self, execution_id: str):
        handle = ExecutionHandle(execution_id)
        try:
            state = self.executor.status(handle)
        except ExecutionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if state in ("queued", "running"):
            raise HTTPException(status_code=409, detail="execution is not complete")
        return self.executor.wait(handle)

    def bundle_for(self, execution_id: str) -> bytes | None:
        result = self.result_for(execution_id)
        request = self.request_for(execution_id)
        if result.commit_sha is None or result.diff_ref is None:
            raise HTTPException(
                status_code=404, detail="execution has no commit bundle"
            )
        if result.commit_sha.lower() == request.base_sha.lower():
            return None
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


def create_app(executor: LocalExecutor, worktrees: WorktreeManager) -> FastAPI:
    """Build the Worker Service app around a service-owned LocalExecutor."""
    service = _WorkerService(executor, worktrees)
    app = FastAPI(title="CodeFury Worker Service", version="0.1.0")
    app.state.worker_service = service

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/executions", status_code=202)
    def submit_execution(payload: dict[str, Any]) -> dict[str, str]:
        handle = service.submit(payload)
        return {"execution_id": handle.execution_id, "state": executor.status(handle)}

    @app.get("/executions/{execution_id}")
    def execution_status(execution_id: str) -> dict[str, str]:
        try:
            state = executor.status(ExecutionHandle(execution_id))
        except ExecutionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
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
        try:
            cancelled = executor.cancel(ExecutionHandle(execution_id))
        except ExecutionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"cancelled": cancelled}

    @app.post("/reviews", status_code=204)
    def resolve_review(payload: ReviewRequest) -> Response:
        try:
            executor.resolve_review(payload.task_id, payload.attempt, payload.retry)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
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
    executor = LocalExecutor(
        worktrees=worktrees,
        runner=build_runner(config.execution),
        repo_id=args.repo_id,
        worker_timeout_s=config.execution.worker_timeout_s,
        max_workers=config.concurrency.max_workers,
    )
    try:
        uvicorn.run(
            create_app(executor, worktrees),
            host="127.0.0.1",
            port=args.port,
            log_level="info",
        )
    finally:
        executor.shutdown()


if __name__ == "__main__":
    main()
