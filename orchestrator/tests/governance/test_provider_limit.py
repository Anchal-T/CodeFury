"""Atomic short-lived provider admission, independent of PostgreSQL locks."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock
from uuid import uuid4

import pytest

from orchestrator.governance.provider_limit import (
    LimitUnavailable,
    RateLimited,
    RedisWindow,
)


@pytest.mark.parametrize("reply", [False, True, -1, None, b"1", TimeoutError("secret")])
def test_never_admit_without_an_explicit_success(reply):
    client = Mock()
    client.eval.side_effect = [reply]
    window = RedisWindow(client, "demo", requests=3, window_ms=1000)
    with pytest.raises(LimitUnavailable) as error:
        window.acquire()
    assert "secret" not in str(error.value)


def test_limit_is_shared_for_one_account_but_not_another(redis_client):
    account = uuid4().hex
    start = threading.Barrier(16, timeout=10)

    def attempt(_):
        window = RedisWindow(redis_client, account, requests=3, window_ms=10000)
        start.wait()
        try:
            window.acquire()
            return True
        except RateLimited:
            return False

    with ThreadPoolExecutor(16) as pool:
        assert sum(pool.map(attempt, range(16))) == 3
    with pytest.raises(LimitUnavailable):
        RedisWindow(redis_client, account, requests=10, window_ms=10000).acquire()
    RedisWindow(redis_client, uuid4().hex, requests=3, window_ms=10000).acquire()


def test_window_expires_without_being_refreshed_by_denials(redis_client):
    window = RedisWindow(redis_client, uuid4().hex, requests=1, window_ms=500)
    window.acquire()
    time.sleep(0.08)
    before = redis_client.pttl(window.key)
    with pytest.raises(RateLimited):
        window.acquire()
    assert 0 < redis_client.pttl(window.key) <= before < 500
    deadline = time.monotonic() + 3
    while redis_client.exists(window.key) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not redis_client.exists(window.key)
    window.acquire()


def test_invalid_counter_is_not_treated_as_an_empty_window(redis_client):
    window = RedisWindow(redis_client, uuid4().hex, requests=3, window_ms=10000)
    window.acquire()
    redis_client.hset(window.key, "used", 0)
    with pytest.raises(LimitUnavailable):
        window.acquire()
