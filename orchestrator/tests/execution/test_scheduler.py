"""Tests for pure worker-node scheduling."""

from __future__ import annotations

import pytest
from orchestrator.execution.node_registry import WorkerNodeStatus
from orchestrator.execution.scheduler import NoCapacityError, NodeScheduler


def _node(
    node_id: str,
    *,
    capacity: int = 4,
    active: int = 0,
    runtimes: tuple[str, ...] = ("process",),
    online: bool = True,
) -> WorkerNodeStatus:
    return WorkerNodeStatus(
        node_id=node_id,
        base_url=f"http://127.0.0.1:{8765 + ord(node_id[-1])}",
        online=online,
        service_id=f"service-{node_id}" if online else None,
        supported_runtimes=runtimes if online else (),
        capacity_slots=capacity if online else 0,
        active_executions=active if online else 0,
    )


def test_select_filters_offline_and_unsupported_runtime_nodes() -> None:
    supported = _node("worker-a", runtimes=("process", "docker"))
    nodes = [
        _node("worker-b", online=False),
        _node("worker-c", runtimes=("docker",)),
        supported,
    ]

    assert NodeScheduler.select(nodes, "process", {}) is supported


def test_select_enforces_capacity_using_live_and_persisted_loads() -> None:
    persisted_full = _node("worker-a", capacity=2, active=0)
    live_full = _node("worker-b", capacity=2, active=2)
    available = _node("worker-c", capacity=2, active=1)

    selected = NodeScheduler.select(
        [persisted_full, live_full, available],
        "process",
        {"worker-a": 2, "worker-c": 0},
    )

    assert selected is available


def test_select_chooses_lowest_relative_utilization() -> None:
    one_of_four = _node("worker-a", capacity=4, active=1)
    one_of_two = _node("worker-b", capacity=2, active=1)

    assert NodeScheduler.select([one_of_four, one_of_two], "process", {}) is one_of_four


def test_persisted_load_is_used_when_higher_than_health_count() -> None:
    lightly_reported = _node("worker-a", capacity=4, active=0)
    other = _node("worker-b", capacity=4, active=1)

    selected = NodeScheduler.select(
        [lightly_reported, other], "process", {"worker-a": 3}
    )

    assert selected is other


def test_equal_utilization_uses_node_id_tie_breaker() -> None:
    worker_b = _node("worker-b", capacity=4, active=2)
    worker_a = _node("worker-a", capacity=2, active=1)

    assert NodeScheduler.select([worker_b, worker_a], "process", {}) is worker_a


def test_select_raises_clear_error_when_no_capacity_matches() -> None:
    with pytest.raises(NoCapacityError, match="no worker node has available capacity"):
        NodeScheduler.select([_node("worker-a", capacity=1, active=1)], "process", {})
