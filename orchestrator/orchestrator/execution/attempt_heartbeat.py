"""Renew a durable attempt lease while a synchronous worker call is blocked."""

from __future__ import annotations

from threading import Event, Lock, Thread
from typing import Generic, Protocol, TypeVar

LeaseT = TypeVar("LeaseT")


class LeaseHeartbeatStore(Protocol[LeaseT]):
    def heartbeat_attempt(
        self, lease: LeaseT, lease_seconds: int = 30
    ) -> LeaseT | None: ...


class AttemptLeaseLostError(RuntimeError):
    """The lease could not be renewed, so this worker cannot publish a result."""


class AttemptAlreadyClaimedError(RuntimeError):
    """Another coordinator owns the active task attempt."""


class AttemptHeartbeat(Generic[LeaseT]):
    """Renew a lease in a daemon thread until the blocking operation finishes."""

    def __init__(
        self,
        store: LeaseHeartbeatStore[LeaseT],
        lease: LeaseT,
        lease_seconds: int = 30,
    ) -> None:
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        self._store = store
        self._lease = lease
        self._lease_seconds = lease_seconds
        self._interval = min(10.0, lease_seconds / 3)
        self._stop = Event()
        self._lost = Event()
        self._lock = Lock()
        self._error: Exception | None = None
        self._thread = Thread(target=self._renew, name="attempt-lease-heartbeat", daemon=True)

    @property
    def lease(self) -> LeaseT:
        with self._lock:
            return self._lease

    @property
    def lost(self) -> bool:
        return self._lost.is_set()

    def __enter__(self) -> "AttemptHeartbeat[LeaseT]":
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        self._thread.join()

    def _renew(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                renewed = self._store.heartbeat_attempt(
                    self.lease, self._lease_seconds
                )
            except Exception as exc:
                self._error = exc
                self._lost.set()
                return
            if renewed is None:
                self._lost.set()
                return
            with self._lock:
                self._lease = renewed

    def raise_if_lost(self) -> None:
        if not self.lost:
            return
        error = AttemptLeaseLostError("attempt lease was lost before completion")
        if self._error is not None:
            raise error from self._error
        raise error
