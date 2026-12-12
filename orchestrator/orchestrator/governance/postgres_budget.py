"""Admission and usage receipts scoped to one durable PostgreSQL budget."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


class BudgetExceeded(RuntimeError):
    """The complete upper bound does not fit; nothing was dispatched."""


class UsageUnknown(RuntimeError):
    """An active or possibly billed call holds its full reservation."""


@dataclass(frozen=True)
class Charge:
    tokens: int
    nanodollars: int

    def __post_init__(self) -> None:
        for amount in (self.tokens, self.nanodollars):
            if type(amount) is not int or not 0 <= amount < 2**63:
                raise ValueError("charges must be non-negative signed 64-bit integers")


_SCHEMA = """
CREATE TABLE IF NOT EXISTS model_budgets (
    scope TEXT PRIMARY KEY,
    token_cap BIGINT NOT NULL CHECK (token_cap >= 0),
    spend_cap BIGINT NOT NULL CHECK (spend_cap >= 0)
);
CREATE TABLE IF NOT EXISTS model_calls (
    scope TEXT NOT NULL REFERENCES model_budgets(scope),
    request_id TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    reserved_tokens BIGINT NOT NULL CHECK (reserved_tokens > 0),
    reserved_nanos BIGINT NOT NULL CHECK (reserved_nanos >= 0),
    actual_tokens BIGINT CHECK (actual_tokens >= 0),
    actual_nanos BIGINT CHECK (actual_nanos >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY(scope, request_id),
    CHECK ((actual_tokens IS NULL) = (actual_nanos IS NULL))
)
"""


class PostgresBudget:
    """One scope per bounded run. Sum the rows, not a second mutable counter."""

    def __init__(self, dsn: str, scope: str, cap: Charge) -> None:
        if not scope.strip() or not dsn.strip():
            raise ValueError("expected a PostgreSQL DSN and budget scope")
        self._scope = scope
        self._dsn = dsn
        with self._connect() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(hashtext('codefury.model.v1'))")
            conn.execute(_SCHEMA)
            conn.execute(
                "INSERT INTO model_budgets(scope, token_cap, spend_cap) "
                "VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                (scope, cap.tokens, cap.nanodollars),
            )
            if self._lock(conn) != (cap.tokens, cap.nanodollars):
                raise ValueError("inconsistent caps for existing model budget")

    def _connect(self):
        import psycopg

        conn = psycopg.connect(self._dsn, connect_timeout=5)
        # Read the ledger in a fresh statement snapshot *after* locking scope.
        conn.isolation_level = psycopg.IsolationLevel.READ_COMMITTED
        return conn

    def _lock(self, conn) -> tuple[int, int]:
        return conn.execute(
            "SELECT token_cap, spend_cap FROM model_budgets WHERE scope=%s FOR UPDATE",
            (self._scope,),
        ).fetchone()

    def reserve(
        self,
        request_id: str,
        fingerprint: str,
        maximum: Charge,
        admit: Callable[[], None],
    ) -> Charge | None:
        """Return a settled receipt on replay; otherwise commit a new hold.

        Only the bounded Redis check runs inside the transaction. A denial
        rolls it back. Commit before any provider I/O, even on slow responses.
        """
        if not request_id.strip() or not fingerprint or not maximum.tokens:
            raise ValueError("request identity and a positive token hold are required")
        with self._connect() as conn:
            token_cap, spend_cap = self._lock(conn)
            row = conn.execute(
                "SELECT fingerprint, actual_tokens, actual_nanos FROM model_calls "
                "WHERE scope=%s AND request_id=%s",
                (self._scope, request_id),
            ).fetchone()
            if row:
                if row[0] != fingerprint:
                    raise ValueError("request ID reused for a different call")
                if row[1] is None:
                    raise UsageUnknown("request in progress or usage unconfirmed")
                return Charge(row[1], row[2])

            tokens, nanos = conn.execute(
                "SELECT COALESCE(sum(COALESCE(actual_tokens, reserved_tokens)), 0), "
                "COALESCE(sum(COALESCE(actual_nanos, reserved_nanos)), 0) "
                "FROM model_calls WHERE scope=%s",
                (self._scope,),
            ).fetchone()
            if (
                tokens + maximum.tokens > token_cap
                or nanos + maximum.nanodollars > spend_cap
            ):
                raise BudgetExceeded("insufficient token or spend allowance")
            conn.execute(
                "INSERT INTO model_calls(scope, request_id, fingerprint, "
                "reserved_tokens, reserved_nanos) VALUES (%s, %s, %s, %s, %s)",
                (
                    self._scope,
                    request_id,
                    fingerprint,
                    maximum.tokens,
                    maximum.nanodollars,
                ),
            )
            admit()
        return None

    def settle(self, request_id: str, actual: Charge) -> None:
        """Record even an overrun. Confirmed usage is immutable on retries."""
        with self._connect() as conn:
            self._lock(conn)
            row = conn.execute(
                "SELECT actual_tokens, actual_nanos FROM model_calls "
                "WHERE scope=%s AND request_id=%s",
                (self._scope, request_id),
            ).fetchone()
            if row is None:
                raise KeyError("unknown model request")
            if row[0] is not None:
                if Charge(*row) != actual:
                    raise ValueError("conflicting usage receipt")
                return
            conn.execute(
                "UPDATE model_calls SET actual_tokens=%s, actual_nanos=%s "
                "WHERE scope=%s AND request_id=%s",
                (actual.tokens, actual.nanodollars, self._scope, request_id),
            )
