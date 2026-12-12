"""An optional, account-wide, first-request-anchored Redis window."""

from __future__ import annotations

from hashlib import sha256
from typing import Protocol


class ScriptClient(Protocol):
    def eval(self, script: str, numkeys: int, *args: str | int) -> object: ...


class RateLimited(RuntimeError):
    """No slot in this window. No request was sent."""


class LimitUnavailable(RuntimeError):
    """Cannot prove admission. No request was sent."""


# One key per provider account, not per caller, role, model or budget.
# Never extend the window on denial. Reject mismatched limits during rollout.
_TAKE = """
local key = KEYS[1]
if redis.call('EXISTS', key) == 0 then
    redis.call('HSET', key, 'cap', ARGV[1], 'ms', ARGV[2], 'used', 1)
    redis.call('PEXPIRE', key, ARGV[2])
    return 1
end
local values = redis.call('HMGET', key, 'cap', 'ms', 'used')
if values[1] ~= ARGV[1] or values[2] ~= ARGV[2] or redis.call('PTTL', key) < 0 then
    return -1
end
local used = tonumber(values[3])
if not used or used < 1 then return -1 end
if used >= tonumber(ARGV[1]) then return 0 end
redis.call('HINCRBY', key, 'used', 1)
return 1
"""


class RedisWindow:
    def __init__(
        self, client: ScriptClient, account: str, *, requests: int, window_ms: int
    ) -> None:
        if not account.strip() or any(
            type(n) is not int or not 1 <= n <= 2**31 - 1 for n in (requests, window_ms)
        ):
            raise ValueError(
                "expected provider account, positive requests and window_ms"
            )
        self._client = client
        self.key = "codefury:llm:v1:" + sha256(account.encode()).hexdigest()
        self._args = (requests, window_ms)

    def acquire(self) -> None:
        try:
            result = self._client.eval(_TAKE, 1, self.key, *self._args)
        except Exception:  # noqa: BLE001 - optional clients share no exception base
            # Do not echo connection URLs, credentials or client diagnostics.
            raise LimitUnavailable("provider limit unavailable") from None
        if type(result) is int and result == 0:
            raise RateLimited("provider window full")
        if type(result) is not int or result != 1:
            raise LimitUnavailable("invalid or inconsistent provider window")
