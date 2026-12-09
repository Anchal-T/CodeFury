"""Pure lowest-relative-utilization selection for worker node snapshots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction

from orchestrator.execution.node_registry import WorkerNodeStatus


class NoCapacityError(RuntimeError):
    """Raised when no online node can accept the requested runtime."""


class NodeScheduler:
    @staticmethod
    def select(
        nodes: Sequence[WorkerNodeStatus],
        runtime: str,
        assignment_loads: Mapping[str, int],
    ) -> WorkerNodeStatus:
        """Select the least-utilized node with capacity for ``runtime``.

        The effective load includes both live executions and persisted
        assignments, so stale or delayed health counts cannot understate work.
        """
        candidates: list[tuple[Fraction, str, WorkerNodeStatus]] = []
        for node in nodes:
            if not node.online or runtime not in node.supported_runtimes:
                continue
            if node.capacity_slots <= 0:
                continue
            load = max(node.active_executions, assignment_loads.get(node.node_id, 0))
            if load >= node.capacity_slots:
                continue
            candidates.append((Fraction(load, node.capacity_slots), node.node_id, node))

        if not candidates:
            raise NoCapacityError(
                f"no worker node has available capacity for runtime {runtime!r}"
            )
        return min(candidates, key=lambda candidate: (candidate[0], candidate[1]))[2]
