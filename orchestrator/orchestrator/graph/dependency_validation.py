"""Dependency graph validation: errors, id checks, and cycle detection."""

from collections import deque
from collections.abc import Iterable, Sequence, Set as AbstractSet

from orchestrator.contracts import Task

__all__ = [
    "DependencyCycleError",
    "DependencyGraphError",
    "DuplicateTaskIdError",
    "InvalidTaskIdError",
    "MissingDependencyError",
    "validate_dependency_graph",
]


class DependencyGraphError(ValueError):
    pass


class InvalidTaskIdError(DependencyGraphError):
    pass


class DuplicateTaskIdError(DependencyGraphError):
    def __init__(
        self,
        task_ids: Iterable[str] = (),
        message: str | None = None,
    ) -> None:
        self.task_ids = tuple(task_ids)
        super().__init__(
            message or f"duplicate task id(s): {', '.join(self.task_ids)}"
        )


class MissingDependencyError(DependencyGraphError):
    def __init__(
        self,
        missing: dict[str, tuple[str, ...]] | None = None,
        message: str | None = None,
    ) -> None:
        self.missing = {
            task_id: tuple(deps) for task_id, deps in (missing or {}).items()
        }
        details = "; ".join(
            f"{task_id} -> {', '.join(deps)}"
            for task_id, deps in self.missing.items()
        )
        super().__init__(message or f"missing dependencies: {details}")


class DependencyCycleError(DependencyGraphError):
    def __init__(
        self,
        cycle: Iterable[str] = (),
        message: str | None = None,
    ) -> None:
        self.cycle = tuple(cycle)
        super().__init__(
            message or f"dependency cycle: {' -> '.join(self.cycle)}"
        )


def validate_dependency_graph(
    tasks: Sequence[Task],
    *,
    known_ids: AbstractSet[str] = frozenset(),
) -> None:
    task_list = list(tasks)
    known = set(known_ids)
    _check_ids(task_list, known)
    allowed = {task.id for task in task_list} | known
    missing: dict[str, tuple[str, ...]] = {}
    for task in task_list:
        absent = tuple(
            dep for dep in _dedupe_ids(task.dependencies) if dep not in allowed
        )
        if absent:
            missing[task.id] = absent
    if missing:
        raise MissingDependencyError(missing)
    cycle = _find_cycle(task_list)
    if cycle is not None:
        raise DependencyCycleError(cycle)


def _check_ids(tasks: list[Task], known_ids: set[str]) -> None:
    has_blank = (
        any(not task.id.strip() for task in tasks)
        or any(not dep.strip() for task in tasks for dep in task.dependencies)
        or any(not known_id.strip() for known_id in known_ids)
    )
    if has_blank:
        raise InvalidTaskIdError("task and dependency ids must not be blank")
    seen: set[str] = set()
    duplicates: set[str] = set()
    for task in tasks:
        if task.id in seen or task.id in known_ids:
            duplicates.add(task.id)
        seen.add(task.id)
    if duplicates:
        ordered = tuple(
            dict.fromkeys(task.id for task in tasks if task.id in duplicates)
        )
        raise DuplicateTaskIdError(ordered)


def _find_cycle(tasks: list[Task]) -> tuple[str, ...] | None:
    order = [task.id for task in tasks]
    id_set = set(order)
    deps_by_id = {
        task.id: tuple(
            dep for dep in _dedupe_ids(task.dependencies) if dep in id_set
        )
        for task in tasks
    }
    dependents: dict[str, list[str]] = {task_id: [] for task_id in order}
    unresolved: dict[str, int] = {}
    for task_id in order:
        deps = deps_by_id[task_id]
        unresolved[task_id] = len(deps)
        for dep in deps:
            dependents[dep].append(task_id)
    queue: deque[str] = deque(
        task_id for task_id in order if unresolved[task_id] == 0
    )
    processed: set[str] = set()
    while queue:
        node = queue.popleft()
        processed.add(node)
        for dependent in dependents[node]:
            unresolved[dependent] -= 1
            if unresolved[dependent] == 0:
                queue.append(dependent)
    if len(processed) == len(order):
        return None
    residual = [task_id for task_id in order if task_id not in processed]
    return _extract_cycle(residual, deps_by_id)


def _extract_cycle(
    residual: list[str],
    deps_by_id: dict[str, tuple[str, ...]],
) -> tuple[str, ...]:
    residual_set = set(residual)
    path: list[str] = []
    positions: dict[str, int] = {}
    node = residual[0]
    while node not in positions:
        positions[node] = len(path)
        path.append(node)
        node = next(dep for dep in deps_by_id[node] if dep in residual_set)
    start = positions[node]
    return tuple(path[start:] + [node])


def _dedupe_ids(ids: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(ids))
