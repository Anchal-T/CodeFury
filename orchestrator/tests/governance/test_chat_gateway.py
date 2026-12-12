"""No model credentials or live provider: exercise the whole call with MockTransport."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock
from uuid import uuid4

import httpx
import pytest

from orchestrator.governance.chat_gateway import ChatGateway, ChatPolicy, Completion
from orchestrator.governance.postgres_budget import (
    BudgetExceeded,
    Charge,
    PostgresBudget,
    UsageUnknown,
)
from orchestrator.governance.provider_limit import (
    LimitUnavailable,
    RateLimited,
    RedisWindow,
)

POLICY = ChatPolicy("worker", "fixture", 8, 2, 3, 5)
MAXIMUM = Charge(10, 34)
USAGE = {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
ACTUAL = Charge(4, 14)
ALLOWED = {"role": "worker", "model": "fixture"}


def client(handler):
    return httpx.Client(
        base_url="https://fixture.invalid/v1/",
        transport=httpx.MockTransport(handler),
        trust_env=False,
    )


def success():
    return httpx.Response(
        200, json={"choices": [{"message": {"content": "ok"}}], "usage": USAGE}
    )


@pytest.mark.parametrize("role,model", [("manager", "fixture"), ("worker", "other")])
def test_policy_precedes_any_budget_or_provider_call(role, model):
    http, budget, window = Mock(), Mock(), Mock()
    gateway = ChatGateway(http, budget, window, POLICY)
    with pytest.raises(PermissionError):
        gateway.complete("req", "prompt", role=role, model=model)
    assert not (budget.mock_calls or window.mock_calls or http.mock_calls)


def test_replay_while_in_flight_and_after_restart(pg_dsn, redis_client):
    scope = uuid4().hex
    account = uuid4().hex
    started, finish = Event(), Event()

    def provider(request):
        started.set()
        assert finish.wait(10)
        return success()

    handler = Mock(side_effect=provider)
    with client(handler) as http, ThreadPoolExecutor(1) as pool:

        def connect():
            ledger = PostgresBudget(pg_dsn, scope, MAXIMUM)
            window = RedisWindow(redis_client, account, requests=1, window_ms=10000)
            return ChatGateway(http, ledger, window, POLICY)

        first = pool.submit(connect().complete, "req", "prompt", **ALLOWED)
        try:
            assert started.wait(10)
            with pytest.raises(UsageUnknown):
                connect().complete("req", "prompt", **ALLOWED)
            with pytest.raises(BudgetExceeded):
                connect().complete("new", "prompt", **ALLOWED)
        finally:
            finish.set()
        assert first.result(timeout=10) == Completion("ok", ACTUAL)
        assert connect().complete("req", "prompt", **ALLOWED) == Completion(
            None, ACTUAL
        )
        with pytest.raises(ValueError, match="reused"):
            connect().complete("req", "different prompt", **ALLOWED)
        assert handler.call_count == 1
        request = handler.call_args.args[0]
        assert request.url.path == "/v1/chat/completions"
        assert json.loads(request.content) == {
            "model": "fixture",
            "messages": [{"role": "user", "content": "prompt"}],
            "max_completion_tokens": 2,
        }


def test_redis_outage_and_rate_denial_rollback_before_retry(pg_dsn, redis_client):
    budget = PostgresBudget(pg_dsn, uuid4().hex, MAXIMUM)
    outage = Mock()
    outage.eval.side_effect = ConnectionError()
    account = uuid4().hex
    handler = Mock(return_value=success())
    with client(handler) as http:
        offline = RedisWindow(outage, account, requests=1, window_ms=10000)
        with pytest.raises(LimitUnavailable):
            ChatGateway(http, budget, offline, POLICY).complete(
                "req", "prompt", **ALLOWED
            )
        busy = RedisWindow(redis_client, account, requests=1, window_ms=10000)
        busy.acquire()
        with pytest.raises(RateLimited):
            ChatGateway(http, budget, busy, POLICY).complete("req", "prompt", **ALLOWED)
        handler.assert_not_called()
        # Another account slot can serve the same request: neither rejection
        # above left a hold or a provider decision.
        free = RedisWindow(redis_client, uuid4().hex, requests=1, window_ms=10000)
        result = ChatGateway(http, budget, free, POLICY).complete(
            "req", "prompt", **ALLOWED
        )
        assert result == Completion("ok", ACTUAL)
        assert handler.call_count == 1


@pytest.mark.parametrize(
    "failure",
    [
        httpx.ReadTimeout("no reply"),
        httpx.Response(503),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"usage": {**USAGE, "total_tokens": 0}}),
        httpx.Response(200, json={"usage": {**USAGE, "completion_tokens": True}}),
    ],
)
def test_unknown_usage_holds_full_allowance_until_operator_receipt(
    pg_dsn, redis_client, failure
):
    window = RedisWindow(redis_client, uuid4().hex, requests=5, window_ms=10000)
    budget = PostgresBudget(pg_dsn, uuid4().hex, MAXIMUM)
    handler = Mock(side_effect=[failure])
    with client(handler) as http:
        gateway = ChatGateway(http, budget, window, POLICY)
        for _ in range(2):
            with pytest.raises(UsageUnknown):
                gateway.complete("req", "prompt", **ALLOWED)
        with pytest.raises(BudgetExceeded):
            gateway.complete("other", "prompt", **ALLOWED)
        budget.settle("req", ACTUAL)
        assert gateway.complete("req", "prompt", **ALLOWED) == Completion(None, ACTUAL)
        assert handler.call_count == 1


def test_usage_is_recorded_even_if_the_answer_is_not_text(pg_dsn, redis_client):
    window = RedisWindow(redis_client, uuid4().hex, requests=5, window_ms=10000)
    budget = PostgresBudget(pg_dsn, uuid4().hex, MAXIMUM)
    handler = Mock(return_value=httpx.Response(200, json={"usage": USAGE}))
    with client(handler) as http:
        gateway = ChatGateway(http, budget, window, POLICY)
        with pytest.raises(ValueError, match="usage recorded"):
            gateway.complete("req", "prompt", **ALLOWED)
        assert gateway.complete("req", "prompt", **ALLOWED) == Completion(None, ACTUAL)
        assert handler.call_count == 1


@pytest.mark.parametrize("committed", [True, False])
def test_lost_settlement_ack_never_repeats_a_model_call(
    pg_dsn, redis_client, monkeypatch, committed
):
    import psycopg

    budget = PostgresBudget(pg_dsn, uuid4().hex, MAXIMUM)
    window = RedisWindow(redis_client, uuid4().hex, requests=3, window_ms=10000)
    settle = budget.settle

    def lose_ack(request_id, charge):
        if committed:
            settle(request_id, charge)
        raise psycopg.OperationalError("acknowledgement lost")

    handler = Mock(return_value=success())
    with client(handler) as http:
        gateway = ChatGateway(http, budget, window, POLICY)
        with monkeypatch.context() as fault:
            fault.setattr(budget, "settle", lose_ack)
            with pytest.raises(UsageUnknown):
                gateway.complete("req", "prompt", **ALLOWED)
        if not committed:
            with pytest.raises(UsageUnknown):
                gateway.complete("req", "prompt", **ALLOWED)
            settle("req", ACTUAL)
        assert gateway.complete("req", "prompt", **ALLOWED) == Completion(None, ACTUAL)
        assert handler.call_count == 1
