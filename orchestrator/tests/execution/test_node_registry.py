"""Tests for worker-node health discovery."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock

import httpx
import orchestrator.execution.node_registry as node_registry_module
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
    # Plain HTTP is restricted to the canonical loopback hosts even in the
    # loopback range (ANC-24 shared endpoint validation).
    node = WorkerNodeConfig("worker-a", "http://127.0.0.2:8765")
    with pytest.raises(ValueError, match="non-loopback"):
        NodeRegistry([node])


def test_unexpected_probe_errors_are_not_silenced() -> None:
    node = WorkerNodeConfig("worker-a", "http://127.0.0.1:8765")

    def handler(_: httpx.Request) -> httpx.Response:
        raise RuntimeError("unexpected test failure")

    with _client(handler) as client:
        with pytest.raises(RuntimeError, match="unexpected test failure"):
            NodeRegistry([node], client=client).probe()


def test_probe_bounds_concurrent_health_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    max_workers = 3
    monkeypatch.setattr(node_registry_module, "_MAX_CONCURRENT_PROBES", max_workers)
    nodes = [
        WorkerNodeConfig(f"worker-{index}", f"http://127.0.0.1:{9100 + index}")
        for index in range(8)
    ]
    lock = Lock()
    at_limit = Event()
    over_limit = Event()
    release = Event()
    active = 0
    peak_active = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal active, peak_active
        with lock:
            active += 1
            peak_active = max(peak_active, active)
            if active == max_workers:
                at_limit.set()
            elif active > max_workers:
                over_limit.set()
        try:
            release.wait(timeout=2)
            return httpx.Response(200, json=_healthy_payload())
        finally:
            with lock:
                active -= 1

    with _client(handler) as client, ThreadPoolExecutor(max_workers=1) as probe_runner:
        registry = NodeRegistry(nodes, client=client)
        probe_future = probe_runner.submit(registry.probe)
        try:
            assert at_limit.wait(timeout=2)
            assert not over_limit.wait(timeout=0.1)
        finally:
            release.set()
        statuses = probe_future.result(timeout=3)

    assert peak_active == max_workers
    assert all(status.online for status in statuses)


def test_probe_results_stay_in_config_order_when_probes_finish_out_of_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nodes = [
        WorkerNodeConfig(f"worker-{index}", f"http://127.0.0.1:{9200 + index}")
        for index in range(4)
    ]
    monkeypatch.setattr(node_registry_module, "_MAX_CONCURRENT_PROBES", len(nodes))
    lock = Lock()
    all_started = Event()
    may_finish = [Event() for _ in nodes]
    may_finish[-1].set()
    started = 0
    completion_order: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal started
        port = request.url.port
        assert port is not None
        index = port - 9200
        with lock:
            started += 1
            if started == len(nodes):
                all_started.set()
        assert all_started.wait(timeout=2)
        assert may_finish[index].wait(timeout=2)
        with lock:
            completion_order.append(index)
        if index > 0:
            may_finish[index - 1].set()
        return httpx.Response(
            200, json=_healthy_payload(service_id=f"worker-service-{index}")
        )

    with _client(handler) as client:
        statuses = NodeRegistry(nodes, client=client).probe()

    assert completion_order == [3, 2, 1, 0]
    assert [status.node_id for status in statuses] == [node.node_id for node in nodes]
    assert [status.service_id for status in statuses] == [
        f"worker-service-{index}" for index in range(len(nodes))
    ]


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
