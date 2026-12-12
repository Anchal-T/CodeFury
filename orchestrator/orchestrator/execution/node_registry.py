"""Health discovery for statically configured worker nodes (ANC-24)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import Lock

import httpx

from orchestrator.config_models import (
    WorkerNodeConfig,
    canonical_worker_endpoint_key,
    validate_worker_endpoint,
)

_MAX_CONCURRENT_PROBES = 8


@dataclass(frozen=True)
class WorkerNodeStatus:
    node_id: str
    base_url: str
    online: bool
    service_id: str | None
    supported_runtimes: tuple[str, ...]
    capacity_slots: int
    active_executions: int


class NodeRegistry:
    """Probe each configured node and return its health or an offline status."""

    def __init__(
        self,
        nodes: Sequence[WorkerNodeConfig],
        timeout_s: float = 2.0,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("node health timeout must be a positive finite number")
        self._nodes = tuple(nodes)
        self._nodes_by_id = {node.node_id: node for node in self._nodes}
        if len(self._nodes_by_id) != len(self._nodes):
            raise ValueError("worker node IDs must be unique")
        endpoint_ids: dict[tuple[str, str, int], str] = {}
        for node in self._nodes:
            if not isinstance(node.node_id, str) or not node.node_id.strip():
                raise ValueError("worker node IDs must be nonempty strings")
            if not isinstance(node.base_url, str) or not node.base_url.strip():
                raise ValueError(f"worker node {node.node_id!r} must have a base URL")
            validate_worker_endpoint(
                node.base_url, label=f"worker node {node.node_id!r} base URL"
            )
            endpoint_key = canonical_worker_endpoint_key(node.base_url)
            if endpoint_key in endpoint_ids:
                raise ValueError(
                    f"worker nodes {endpoint_ids[endpoint_key]!r} and "
                    f"{node.node_id!r} share the same endpoint"
                )
            endpoint_ids[endpoint_key] = node.node_id

        self.timeout_s = float(timeout_s)
        self._tokens: dict[str, str | None] = {}
        for node in self._nodes:
            endpoint = validate_worker_endpoint(
                node.base_url, label=f"worker node {node.node_id!r} base URL"
            )
            self._tokens[node.node_id] = node.credentials.token_for(endpoint)
            if client is not None and endpoint.requires_authentication:
                raise ValueError(
                    "pre-built HTTP clients are only supported for loopback "
                    "worker nodes; managed credentials own token handling "
                    "and TLS verification for remote nodes"
                )
        self._client = client or httpx.Client(timeout=self.timeout_s, verify=True)
        self._owns_client = client is None
        self._injected_client = client is not None
        self._per_node_clients: dict[str, httpx.Client] = {}
        self._service_ids: dict[str, str] = {}
        self._lock = Lock()

    def _client_for(self, node: WorkerNodeConfig) -> httpx.Client:
        if self._injected_client:
            return self._client
        if node.tls_ca_file:
            existing = self._per_node_clients.get(node.node_id)
            if existing is None:
                existing = httpx.Client(
                    timeout=self.timeout_s, verify=node.credentials.verify()
                )
                self._per_node_clients[node.node_id] = existing
            return existing
        return self._client

    def probe(self) -> list[WorkerNodeStatus]:
        """Probe configured nodes concurrently and return results in config order."""
        if len(self._nodes) < 2:
            return [self.probe_node(node.node_id) for node in self._nodes]

        with ThreadPoolExecutor(
            max_workers=min(len(self._nodes), _MAX_CONCURRENT_PROBES)
        ) as executor:
            return list(
                executor.map(self.probe_node, (node.node_id for node in self._nodes))
            )

    def probe_node(self, node_id: str) -> WorkerNodeStatus:
        """Probe one configured node without scanning the rest of the fleet."""
        node = self._nodes_by_id.get(node_id)
        if node is None:
            raise KeyError(f"unknown worker node {node_id!r}")
        return self._probe_node(node)

    def snapshot(self) -> list[WorkerNodeStatus]:
        """Return a fresh health snapshot for every configured node."""
        return self.probe()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
            for per_node_client in self._per_node_clients.values():
                per_node_client.close()

    def __enter__(self) -> NodeRegistry:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _probe_node(self, node: WorkerNodeConfig) -> WorkerNodeStatus:
        try:
            token = self._tokens.get(node.node_id)
            headers = node.credentials.authorization_headers(token) or None
            response = self._client_for(node).get(
                f"{node.base_url.rstrip('/')}/health",
                timeout=self.timeout_s,
                headers=headers,
            )
            response.raise_for_status()
            health = _parse_health(response.json())
            if health is None:
                return _offline(node)

            service_id, runtimes, capacity, active = health
            with self._lock:
                previous_service_id = self._service_ids.get(node.node_id)
                if (
                    previous_service_id is not None
                    and previous_service_id != service_id
                ):
                    return _offline(node)
                self._service_ids[node.node_id] = service_id
            return WorkerNodeStatus(
                node_id=node.node_id,
                base_url=node.base_url,
                online=True,
                service_id=service_id,
                supported_runtimes=runtimes,
                capacity_slots=capacity,
                active_executions=active,
            )
        except (httpx.HTTPError, ValueError):
            # A failed probe must not prevent scheduling against other nodes.
            return _offline(node)


def _parse_health(
    payload: object,
) -> tuple[str, tuple[str, ...], int, int] | None:
    if not isinstance(payload, dict) or payload.get("status") != "ok":
        return None

    service_id = payload.get("service_id")
    runtimes = payload.get("supported_runtimes")
    capacity = payload.get("capacity_slots")
    active = payload.get("active_executions")
    if not isinstance(service_id, str) or not service_id.strip():
        return None
    if not isinstance(runtimes, list) or any(
        not isinstance(runtime, str) or not runtime.strip() for runtime in runtimes
    ):
        return None
    if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
        return None
    if isinstance(active, bool) or not isinstance(active, int) or active < 0:
        return None
    return service_id, tuple(runtimes), capacity, active


def _offline(node: WorkerNodeConfig) -> WorkerNodeStatus:
    return WorkerNodeStatus(
        node_id=node.node_id,
        base_url=node.base_url,
        online=False,
        service_id=None,
        supported_runtimes=(),
        capacity_slots=0,
        active_executions=0,
    )
