"""Cross-coordinator budget serialization and immutable usage receipts."""

import threading
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from orchestrator.governance.postgres_budget import (
    BudgetExceeded,
    Charge,
    PostgresBudget,
    UsageUnknown,
)


@pytest.mark.parametrize("cap", [Charge(30, 5000), Charge(5000, 60)])
def test_concurrent_independent_budget_clients_cannot_oversubscribe(pg_dsn, cap):
    scope = uuid4().hex
    clients = [PostgresBudget(pg_dsn, scope, cap) for _ in range(10)]
    start = threading.Barrier(len(clients), timeout=10)

    def reserve(i):
        start.wait()
        try:
            clients[i].reserve(str(i), "same", Charge(10, 20), lambda: None)
            return True
        except BudgetExceeded:
            return False

    with ThreadPoolExecutor(len(clients)) as pool:
        assert sum(pool.map(reserve, range(len(clients)))) == 3


def test_reconcile_once_and_release_only_the_unused_amount(pg_dsn):
    scope = uuid4().hex
    cap = Charge(10, 20)
    original = PostgresBudget(pg_dsn, scope, cap)
    original.reserve("one", "A", cap, lambda: None)
    replay = PostgresBudget(pg_dsn, scope, cap)
    with pytest.raises(UsageUnknown):
        replay.reserve("one", "A", cap, lambda: pytest.fail("reauthorized"))
    with pytest.raises(ValueError, match="caps"):
        PostgresBudget(pg_dsn, scope, Charge(11, 20))
    actual = Charge(3, 5)
    original.settle("one", actual)
    replay.settle("one", actual)
    with pytest.raises(ValueError, match="conflicting"):
        replay.settle("one", Charge(0, 0))
    with pytest.raises(KeyError):
        replay.settle("missing", actual)
    assert (
        replay.reserve("one", "A", cap, lambda: pytest.fail("reauthorized")) == actual
    )
    with pytest.raises(BudgetExceeded):
        replay.reserve("two", "B", Charge(7, 16), lambda: None)
    replay.reserve("two", "B", Charge(7, 15), lambda: None)
    with pytest.raises(BudgetExceeded):
        original.reserve("three", "C", Charge(1, 0), lambda: None)


def test_overrun_is_not_clipped_to_the_hold(pg_dsn):
    budget = PostgresBudget(pg_dsn, uuid4().hex, Charge(10, 40))
    budget.reserve("one", "A", Charge(1, 1), lambda: None)
    budget.settle("one", Charge(12, 50))
    assert budget.reserve("one", "A", Charge(1, 1), lambda: None) == Charge(12, 50)
    with pytest.raises(BudgetExceeded):
        budget.reserve("two", "B", Charge(1, 1), lambda: None)


@pytest.mark.parametrize("invalid", [-1, True, 2**63, 0.25])
def test_no_negative_or_fractional_charges(invalid):
    with pytest.raises(ValueError):
        Charge(1, invalid)
