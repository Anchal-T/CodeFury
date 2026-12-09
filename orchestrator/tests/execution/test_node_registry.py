"""Tests for worker-node health discovery."""

from __future__ import annotations

from collections.abc import Callable

import httpx
import pytest
from orchestrator.config_models import WorkerNodeConfig
from orchestrator.execution.node_registry import NodeRegistry


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _healthy_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "status": "ok",
        "service_id": "worker-service-a",
        "supported_runtimes": ["process", "docker"],
        "capacity_slots": 4,
        "active_executions": 1,
    }
    payload.update(overrides)
    return payload


def test_probe_returns_online_and_offline_status_for_each_configured_node() -> None:
    nodes = [
        WorkerNodeConfig("worker-a", "http://127.0.0.1:8765"),
        WorkerNodeConfig("worker-b", "http://localhost:8766"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.port == 8766:
            raise httpx.ConnectError("unreachable", request=request)
        assert request.url.path == "/health"
        return httpx.Response(200, json=_healthy_payload())

    with _client(handler) as client:
        statuses = NodeRegistry(nodes, timeout_s=0.5, client=client).snapshot()

    assert [status.node_id for status in statuses] == ["worker-a", "worker-b"]
    assert statuses[0].online is True
    assert statuses[0].service_id == "worker-service-a"
    assert statuses[0].supported_runtimes == ("process", "docker")
    assert statuses[0].capacity_slots == 4
    assert statuses[0].active_executions == 1
    assert statuses[1].online is False
    assert statuses[1].service_id is None
    assert statuses[1].capacity_slots == 0


@pytest.mark.parametrize(
    "payload",
    [
        {"status": "error"},
        _healthy_payload(service_id=""),
        _healthy_payload(service_id=42),
        _healthy_payload(supported_runtimes="process"),
        _healthy_payload(supported_runtimes=["process", 4]),
        _healthy_payload(capacity_slots=0),
        _healthy_payload(capacity_slots=True),
        _healthy_payload(active_executions=-1),
        _healthy_payload(active_executions=False),
    ],
)
def test_invalid_health_payload_is_offline(payload: dict[str, object]) -> None:
    node = WorkerNodeConfig("worker-a", "http://127.0.0.1:8765")
    with _client(lambda _: httpx.Response(200, json=payload)) as client:
        status = NodeRegistry([node], client=client).probe()[0]

    assert status.online is False
    assert status.service_id is None


def test_non_json_response_is_offline() -> None:
    node = WorkerNodeConfig("worker-a", "http://127.0.0.1:8765")
    with _client(lambda _: httpx.Response(200, text="not json")) as client:
        status = NodeRegistry([node], client=client).probe()[0]

    assert status.online is False


def test_registry_rejects_duplicate_canonical_worker_endpoints() -> None:
    nodes = [
        WorkerNodeConfig("worker-a", "http://localhost:8765"),
        WorkerNodeConfig("worker-b", "http://127.0.0.1:8765/"),
    ]
    with pytest.raises(ValueError, match="share the same endpoint"):
        NodeRegistry(nodes)


def test_registry_rejects_other_ipv4_loopback_addresses() -> None:
    node = WorkerNodeConfig("worker-a", "http://127.0.0.2:8765")
    with pytest.raises(ValueError, match="loopback host"):
        NodeRegistry([node])


def test_unexpected_probe_errors_are_not_silenced() -> None:
    node = WorkerNodeConfig("worker-a", "http://127.0.0.1:8765")

    def handler(_: httpx.Request) -> httpx.Response:
        raise RuntimeError("unexpected test failure")

    with _client(handler) as client:
        with pytest.raises(RuntimeError, match="unexpected test failure"):
            NodeRegistry([node], client=client).probe()


def test_probe_node_checks_only_the_requested_worker() -> None:
    nodes = [
        WorkerNodeConfig("worker-a", "http://127.0.0.1:8765"),
        WorkerNodeConfig("worker-b", "http://127.0.0.1:8766"),
    ]
    probed_ports: list[int | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        probed_ports.append(request.url.port)
        return httpx.Response(200, json=_healthy_payload())

    with _client(handler) as client:
        registry = NodeRegistry(nodes, client=client)
        status = registry.probe_node("worker-b")

    assert status.node_id == "worker-b"
    assert status.online is True
    assert probed_ports == [8766]


def test_service_id_must_remain_stable_between_probes() -> None:
    node = WorkerNodeConfig("worker-a", "http://127.0.0.1:8765")
    service_ids = iter(["worker-service-a", "worker-service-b"])
    with _client(
        lambda _: httpx.Response(
            200, json=_healthy_payload(service_id=next(service_ids))
        )
    ) as client:
        registry = NodeRegistry([node], client=client)
        assert registry.probe()[0].online is True
        changed_identity = registry.probe()[0]

    assert changed_identity.online is False
