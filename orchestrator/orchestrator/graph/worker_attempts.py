"""Process-local exactly-once coordination for Worker attempt finalization."""

from __future__ import annotations

from concurrent.futures import Future
from threading import Lock
from typing import Callable

from orchestrator.contracts import Report

AttemptKey = tuple[str, str, int]


class WorkerAttemptRegistry:
    """Share one report-producing call for duplicate repository/task/attempt work."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._runs: dict[AttemptKey, Future[Report]] = {}

    def run_once(self, key: AttemptKey, operation: Callable[[], Report]) -> Report:
        with self._lock:
            future = self._runs.get(key)
            owner = future is None
            if future is None:
                future = Future()
                self._runs[key] = future

        if owner:
            try:
                future.set_result(operation())
            except BaseException as exc:
                future.set_exception(exc)
                raise
        return future.result()
