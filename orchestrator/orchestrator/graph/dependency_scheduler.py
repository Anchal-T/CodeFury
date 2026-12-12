"""Pure dependency scheduler: readiness, dispatch pinning, completion."""

from collections import deque
from collections.abc import Iterable, Sequence, Set as AbstractSet
from dataclasses import dataclass
from enum import Enum

from orchestrator.contracts import Task
from orchestrator.graph.dependency_validation import (
    DependencyCycleError, DependencyGraphError, DuplicateTaskIdError, InvalidTaskIdError,
    MissingDependencyError, validate_dependency_graph)

DEPENDENCY_BLOCKED_PREFIX = "dependency blocked"


class TaskScheduleStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    MERGED = "merged"
    FAILED = "failed"
    BLOCKED = "blocked"
    UNKNOWN = "unknown"


class CompletionOutcome(str, Enum):
    MERGED = "merged"
    RETRY = "retry"
    FAILED = "failed"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class CompletionResult:
    accepted: bool
    newly_ready: tuple[str, ...] = ()
    newly_blocked: tuple[str, ...] = ()


class DependencyScheduler:
    """Schedules tasks whose dependencies must merge before they are ready."""

    def __init__(self, tasks: Sequence[Task], *, already_merged: Iterable[str] = (),
                 already_failed: Iterable[str] = (), already_unknown: Iterable[str] = ()) -> None:
        task_list = list(tasks)
        merged = self._dedupe(already_merged)
        failed = self._dedupe(already_failed)
        unknown = self._dedupe(already_unknown)
        self.validate(task_list, known_ids=set(merged) | set(failed) | set(unknown))
        overlap = (set(merged) & set(failed)) | (set(merged) & set(unknown))
        overlap |= set(failed) & set(unknown)
        if overlap:
            raise DuplicateTaskIdError(tuple(sorted(overlap)))
        self._external_status = {
            **dict.fromkeys(merged, TaskScheduleStatus.MERGED),
            **dict.fromkeys(failed, TaskScheduleStatus.FAILED),
            **dict.fromkeys(unknown, TaskScheduleStatus.UNKNOWN),
        }
        self._tasks: dict[str, Task] = {}
        self._deps: dict[str, tuple[str, ...]] = {}
        self._dependents: dict[str, list[str]] = {}
        self._status: dict[str, TaskScheduleStatus] = {}
        self._blocked_roots: dict[str, tuple[str, str]] = {}
        self._attempts: dict[str, int] = {}
        self._pinned: dict[tuple[str, int], str] = {}
        self._completed: set[tuple[str, int]] = set()
        for task in task_list:
            deps = self._dedupe(task.dependencies)
            self._deps[task.id] = deps
            self._tasks[task.id] = self._copy_with_deps(task, deps)
            self._status[task.id] = TaskScheduleStatus.PENDING
            self._dependents.setdefault(task.id, [])
            for dep in deps:
                self._dependents.setdefault(dep, []).append(task.id)
        combined = {**self._external_status, **self._status}
        self._apply_blocking(tuple(self._tasks), self._deps, combined, self._blocked_roots)
        self._status.update({task_id: combined[task_id] for task_id in self._tasks})

    @classmethod
    def validate(cls, tasks: Sequence[Task], *, known_ids: AbstractSet[str] = frozenset()) -> None:
        validate_dependency_graph(tasks, known_ids=known_ids)

    def add_task(self, task: Task) -> tuple[str, ...]:
        return self.add_tasks([task])

    def add_tasks(self, tasks: Sequence[Task]) -> tuple[str, ...]:
        batch = list(tasks)
        if not batch:
            return ()
        self.validate(batch, known_ids=set(self._tasks) | set(self._external_status))
        normalized: dict[str, Task] = {}
        deps_by_id: dict[str, tuple[str, ...]] = {}
        for task in batch:
            deps = self._dedupe(task.dependencies)
            deps_by_id[task.id] = deps
            normalized[task.id] = self._copy_with_deps(task, deps)
        combined = {**self._external_status, **self._status,
                    **dict.fromkeys(deps_by_id, TaskScheduleStatus.PENDING)}
        roots = dict(self._blocked_roots)
        self._apply_blocking(tuple(deps_by_id), deps_by_id, combined, roots)
        for task_id, task in normalized.items():
            self._tasks[task_id] = task
            self._deps[task_id] = deps_by_id[task_id]
            self._status[task_id] = combined[task_id]
            self._dependents.setdefault(task_id, [])
            for dep in deps_by_id[task_id]:
                self._dependents.setdefault(dep, []).append(task_id)
            if combined[task_id] is TaskScheduleStatus.BLOCKED:
                self._blocked_roots[task_id] = roots[task_id]
        return tuple(
            task_id for task_id in deps_by_id
            if self._status[task_id] is TaskScheduleStatus.PENDING
            and self._all_deps_merged(task_id)
        )

    def ready(self) -> list[Task]:
        ready = [
            self._snapshot(self._tasks[task_id]) for task_id in self._tasks
            if self._status[task_id] is TaskScheduleStatus.PENDING
            and self._all_deps_merged(task_id)
        ]
        return sorted(ready, key=lambda task: -task.priority)

    def mark_dispatched(self, task_id: str, attempt: int, base_sha: str) -> bool:
        self._require_task(task_id)
        if attempt < 1:
            raise ValueError(f"attempt must be >= 1: {attempt}")
        if not base_sha.strip():
            raise ValueError("base_sha must be non-empty")
        key = (task_id, attempt)
        if key in self._pinned or self._status[task_id] is not TaskScheduleStatus.PENDING:
            return False
        self._pinned[key] = base_sha
        self._status[task_id] = TaskScheduleStatus.RUNNING
        self._attempts[task_id] = max(self._attempts.get(task_id, 0), attempt)
        return True

    def pinned_base_sha(self, task_id: str, attempt: int) -> str | None:
        return self._pinned.get((task_id, attempt))

    def can_accept_completion(self, task_id: str, attempt: int) -> bool:
        if task_id not in self._tasks:
            return False
        if self._status[task_id] is not TaskScheduleStatus.RUNNING:
            return False
        key = (task_id, attempt)
        return key in self._pinned and key not in self._completed

    def record_completion(self, task_id: str, attempt: int,
                          outcome: CompletionOutcome) -> CompletionResult:
        self._require_task(task_id)
        if attempt < 1:
            raise ValueError(f"attempt must be >= 1: {attempt}")
        outcome = CompletionOutcome(outcome)
        if not self.can_accept_completion(task_id, attempt):
            return CompletionResult(accepted=False)
        self._completed.add((task_id, attempt))
        if outcome is CompletionOutcome.MERGED:
            self._status[task_id] = TaskScheduleStatus.MERGED
            return CompletionResult(True, self._newly_ready(task_id))
        if outcome is CompletionOutcome.RETRY:
            self._status[task_id] = TaskScheduleStatus.PENDING
            return CompletionResult(True)
        self._status[task_id] = TaskScheduleStatus(outcome.value)
        return CompletionResult(True, newly_blocked=self._block_dependents(task_id, outcome))

    def record_merged(self, task_id: str, attempt: int) -> CompletionResult:
        return self.record_completion(task_id, attempt, CompletionOutcome.MERGED)

    def record_retry(self, task_id: str, attempt: int) -> CompletionResult:
        return self.record_completion(task_id, attempt, CompletionOutcome.RETRY)

    def record_failed(self, task_id: str, attempt: int) -> CompletionResult:
        return self.record_completion(task_id, attempt, CompletionOutcome.FAILED)

    def record_unknown(self, task_id: str, attempt: int) -> CompletionResult:
        return self.record_completion(task_id, attempt, CompletionOutcome.UNKNOWN)

    @property
    def tasks(self) -> list[Task]:
        return [self._snapshot(task) for task in self._tasks.values()]

    def get_task(self, task_id: str) -> Task:
        self._require_task(task_id)
        return self._snapshot(self._tasks[task_id])

    def status(self, task_id: str) -> TaskScheduleStatus:
        if task_id in self._status:
            return self._status[task_id]
        return self._external_status[task_id]

    def attempts_made(self, task_id: str) -> int:
        if task_id in self._tasks:
            return self._attempts.get(task_id, 0)
        if task_id in self._external_status:
            return 0
        raise KeyError(task_id)

    @property
    def merged_ids(self) -> list[str]:
        return self._ids_with_status(TaskScheduleStatus.MERGED)

    @property
    def failed_ids(self) -> list[str]:
        return self._ids_with_status(TaskScheduleStatus.FAILED)

    @property
    def blocked_ids(self) -> list[str]:
        return self._ids_with_status(TaskScheduleStatus.BLOCKED)

    @property
    def unknown_ids(self) -> list[str]:
        return self._ids_with_status(TaskScheduleStatus.UNKNOWN)

    @property
    def running_ids(self) -> list[str]:
        return self._ids_with_status(TaskScheduleStatus.RUNNING)

    @property
    def pending_ids(self) -> list[str]:
        return self._ids_with_status(TaskScheduleStatus.PENDING)

    @property
    def is_terminal(self) -> bool:
        active = (TaskScheduleStatus.PENDING, TaskScheduleStatus.RUNNING)
        return all(status not in active for status in self._status.values())

    def blocked_blockers(self) -> list[str]:
        return [self._reason_for(task_id) for task_id in self.blocked_ids]

    def _ids_with_status(self, status: TaskScheduleStatus) -> list[str]:
        external = [tid for tid, s in self._external_status.items() if s is status]
        internal = [tid for tid in self._tasks if self._status[tid] is status]
        return external + internal

    def _reason_for(self, task_id: str) -> str:
        cause, root_id = self._blocked_roots.get(task_id, ("blocked", task_id))
        prefix = DEPENDENCY_BLOCKED_PREFIX
        return f"{prefix}: {task_id} blocked by {cause} prerequisite {root_id}"

    def _require_task(self, task_id: str) -> None:
        if task_id not in self._tasks:
            raise KeyError(task_id)

    def _all_deps_merged(self, task_id: str) -> bool:
        return all(
            self._status.get(dep, self._external_status.get(dep)) is TaskScheduleStatus.MERGED
            for dep in self._deps[task_id]
        )

    def _newly_ready(self, task_id: str) -> tuple[str, ...]:
        pending = TaskScheduleStatus.PENDING
        return tuple(
            dep for dep in self._dependents.get(task_id, ())
            if self._status[dep] is pending and self._all_deps_merged(dep)
        )

    def _block_dependents(self, root_id: str, outcome: CompletionOutcome) -> tuple[str, ...]:
        visited = {root_id}
        queue: deque[str] = deque([root_id])
        newly_blocked: list[str] = []
        while queue:
            current = queue.popleft()
            for dep_id in self._dependents.get(current, ()):
                if dep_id in visited:
                    continue
                visited.add(dep_id)
                queue.append(dep_id)
                if self._status[dep_id] is TaskScheduleStatus.PENDING:
                    self._status[dep_id] = TaskScheduleStatus.BLOCKED
                    self._blocked_roots[dep_id] = (outcome.value, root_id)
                    newly_blocked.append(dep_id)
        return tuple(newly_blocked)

    @staticmethod
    def _dedupe(ids: Iterable[str]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(ids))

    @staticmethod
    def _copy_with_deps(task: Task, deps: tuple[str, ...]) -> Task:
        return task.model_copy(deep=True, update={"dependencies": list(deps)})

    @staticmethod
    def _snapshot(task: Task) -> Task:
        return task.model_copy(deep=True)

    @staticmethod
    def _apply_blocking(order: tuple[str, ...], deps_by_id: dict[str, tuple[str, ...]],
                        statuses: dict[str, TaskScheduleStatus],
                        roots: dict[str, tuple[str, str]]) -> None:
        changed = True
        while changed:
            changed = False
            for task_id in order:
                if statuses.get(task_id) is not TaskScheduleStatus.PENDING:
                    continue
                for dep_id in deps_by_id[task_id]:
                    dep_status = statuses.get(dep_id)
                    if dep_status in (TaskScheduleStatus.FAILED, TaskScheduleStatus.UNKNOWN):
                        roots[task_id] = (dep_status.value, dep_id)
                    elif dep_status is TaskScheduleStatus.BLOCKED:
                        roots[task_id] = roots.get(dep_id, ("blocked", dep_id))
                    else:
                        continue
                    statuses[task_id] = TaskScheduleStatus.BLOCKED
                    changed = True
                    break
