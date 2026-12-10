"""Tests for orchestrator.graph.dependency_scheduler (pure DAG scheduling)."""

from collections.abc import Iterable

import pytest

from orchestrator.contracts import Task
from orchestrator.graph.dependency_scheduler import (
    DEPENDENCY_BLOCKED_PREFIX,
    CompletionOutcome,
    CompletionResult,
    DependencyCycleError,
    DependencyGraphError,
    DependencyScheduler,
    DuplicateTaskIdError,
    InvalidTaskIdError,
    MissingDependencyError,
    TaskScheduleStatus,
)
from orchestrator.graph.dependency_validation import validate_dependency_graph


def make_task(task_id: str, dependencies: Iterable[str] = ()) -> Task:
    return Task(id=task_id, parent_id=None, level=1, goal="g", deliverable="d",
                dependencies=list(dependencies), status="pending")


def ids(tasks: Iterable[Task]) -> list[str]:
    return [task.id for task in tasks]


def diamond() -> DependencyScheduler:
    return DependencyScheduler([
        make_task("a"), make_task("b", ["a"]), make_task("c", ["a"]),
        make_task("d", ["b", "c"]),
    ])


def test_prefix_is_dependency_blocked_not_merge_conflict() -> None:
    assert DEPENDENCY_BLOCKED_PREFIX == "dependency blocked"
    assert not DEPENDENCY_BLOCKED_PREFIX.startswith("merge conflict")


def test_error_hierarchy_and_enums() -> None:
    assert issubclass(DependencyGraphError, ValueError)
    errors = (
        InvalidTaskIdError, DuplicateTaskIdError,
        MissingDependencyError, DependencyCycleError,
    )
    for error in errors:
        assert issubclass(error, DependencyGraphError)
    expected_statuses = ["pending", "running", "merged", "failed", "blocked", "unknown"]
    assert [s.value for s in TaskScheduleStatus] == expected_statuses
    assert [o.value for o in CompletionOutcome] == ["merged", "retry", "failed", "unknown"]
    assert CompletionResult(True) == CompletionResult(True, (), ())


@pytest.mark.parametrize("bad_id", ["", "   ", "\t\n"])
def test_validate_rejects_blank_task_id(bad_id: str) -> None:
    with pytest.raises(InvalidTaskIdError):
        DependencyScheduler.validate([make_task(bad_id)])


@pytest.mark.parametrize("bad_dep", ["", "  "])
def test_validate_rejects_blank_dependency_id(bad_dep: str) -> None:
    with pytest.raises(InvalidTaskIdError):
        DependencyScheduler.validate([make_task("a", [bad_dep])])


def test_validate_rejects_duplicate_ids_within_tasks() -> None:
    with pytest.raises(DuplicateTaskIdError) as caught:
        DependencyScheduler.validate([make_task("a"), make_task("b"), make_task("a")])
    assert caught.value.task_ids == ("a",)


def test_validate_rejects_task_colliding_with_known_ids() -> None:
    with pytest.raises(DuplicateTaskIdError) as caught:
        DependencyScheduler.validate([make_task("b"), make_task("a")], known_ids={"a", "x"})
    assert caught.value.task_ids == ("a",)
    with pytest.raises(DuplicateTaskIdError):
        DependencyScheduler([make_task("ext")], already_merged=["ext"])


def test_validate_rejects_self_dependency_as_cycle() -> None:
    with pytest.raises(DependencyCycleError) as caught:
        DependencyScheduler.validate([make_task("a", ["a"])])
    assert caught.value.cycle == ("a", "a")


def test_validate_rejects_missing_dependencies_with_details() -> None:
    tasks = [make_task("a", ["ghost", "ghost"]), make_task("b", ["a", "void"])]
    with pytest.raises(MissingDependencyError) as caught:
        DependencyScheduler.validate(tasks)
    assert caught.value.missing == {"a": ("ghost",), "b": ("void",)}


def test_validate_known_ids_satisfy_dependencies() -> None:
    DependencyScheduler.validate([make_task("a", ["ext"])], known_ids={"ext"})


def test_validate_detects_cycle_and_reports_path() -> None:
    tasks = [make_task("a", ["c"]), make_task("b", ["a"]), make_task("c", ["b"])]
    with pytest.raises(DependencyCycleError) as caught:
        DependencyScheduler.validate(tasks)
    assert caught.value.cycle == ("a", "c", "b", "a")


def test_duplicate_dependencies_are_deduplicated_in_order() -> None:
    scheduler = DependencyScheduler([make_task("a"), make_task("b", ["a", "a"])])
    assert scheduler.get_task("b").dependencies == ["a"]


def test_diamond_dag_readiness_and_newly_ready() -> None:
    scheduler = diamond()
    assert ids(scheduler.ready()) == ["a"]
    assert scheduler.pending_ids == ["a", "b", "c", "d"]
    scheduler.mark_dispatched("a", 1, "sha-a")
    result = scheduler.record_merged("a", 1)
    assert result == CompletionResult(True, ("b", "c"), ())
    assert ids(scheduler.ready()) == ["b", "c"]
    scheduler.mark_dispatched("b", 1, "sha-b")
    assert scheduler.record_merged("b", 1).newly_ready == ()
    assert ids(scheduler.ready()) == ["c"]
    scheduler.mark_dispatched("c", 1, "sha-c")
    assert scheduler.record_merged("c", 1).newly_ready == ("d",)
    assert not scheduler.is_terminal
    scheduler.mark_dispatched("d", 1, "sha-d")
    assert scheduler.record_merged("d", 1).accepted
    assert scheduler.is_terminal
    assert scheduler.merged_ids == ["a", "b", "c", "d"]
    assert scheduler.ready() == []


def test_independent_branches_progress_separately() -> None:
    scheduler = DependencyScheduler([
        make_task("a"), make_task("b", ["a"]), make_task("x"), make_task("y", ["x"]),
    ])
    assert ids(scheduler.ready()) == ["a", "x"]
    scheduler.mark_dispatched("a", 1, "sha-a")
    scheduler.record_merged("a", 1)
    assert ids(scheduler.ready()) == ["b", "x"]
    scheduler.mark_dispatched("x", 1, "sha-x")
    scheduler.record_failed("x", 1)
    assert scheduler.status("y") is TaskScheduleStatus.BLOCKED
    assert ids(scheduler.ready()) == ["b"]
    assert scheduler.failed_ids == ["x"]


def test_external_merged_makes_task_ready_and_is_visible() -> None:
    scheduler = DependencyScheduler(
        [make_task("a", ["ext"]), make_task("b", ["a"])], already_merged=["ext"]
    )
    assert ids(scheduler.ready()) == ["a"]
    assert scheduler.status("ext") is TaskScheduleStatus.MERGED
    assert scheduler.merged_ids == ["ext"]
    scheduler.mark_dispatched("a", 1, "sha-a")
    assert scheduler.record_merged("a", 1).newly_ready == ("b",)


@pytest.mark.parametrize(
    "external,status,cause",
    [("already_failed", TaskScheduleStatus.FAILED, "failed"),
     ("already_unknown", TaskScheduleStatus.UNKNOWN, "unknown")],
)
def test_external_failure_blocks_transitive_dependents_at_init(external, status, cause) -> None:
    scheduler = DependencyScheduler(
        [make_task("a", ["ext"]), make_task("b", ["a"]), make_task("free")],
        **{external: ["ext"]},
    )
    assert scheduler.status("ext") is status
    assert scheduler.blocked_ids == ["a", "b"]
    assert ids(scheduler.ready()) == ["free"]
    assert scheduler.blocked_blockers() == [
        f"dependency blocked: a blocked by {cause} prerequisite ext",
        f"dependency blocked: b blocked by {cause} prerequisite ext",
    ]
    assert scheduler.is_terminal is False


def test_retry_returns_to_pending_and_keeps_dependents_pending() -> None:
    scheduler = DependencyScheduler([make_task("a"), make_task("b", ["a"])])
    assert scheduler.mark_dispatched("a", 1, "sha-1")
    result = scheduler.record_retry("a", 1)
    assert result == CompletionResult(True, (), ())
    assert scheduler.status("a") is TaskScheduleStatus.PENDING
    assert scheduler.status("b") is TaskScheduleStatus.PENDING
    assert scheduler.blocked_ids == []
    assert scheduler.mark_dispatched("a", 2, "sha-2")
    assert scheduler.pinned_base_sha("a", 2) == "sha-2"
    assert scheduler.record_merged("a", 2).newly_ready == ("b",)


def test_mark_dispatched_pins_sha_and_is_idempotent() -> None:
    scheduler = DependencyScheduler([make_task("a")])
    assert scheduler.mark_dispatched("a", 1, "sha-1") is True
    assert scheduler.status("a") is TaskScheduleStatus.RUNNING
    assert scheduler.attempts_made("a") == 1
    assert scheduler.pinned_base_sha("a", 1) == "sha-1"
    assert scheduler.mark_dispatched("a", 1, "other-sha") is False
    assert scheduler.pinned_base_sha("a", 1) == "sha-1"
    assert scheduler.mark_dispatched("a", 2, "sha-2") is False
    assert scheduler.pinned_base_sha("a", 2) is None
    assert scheduler.attempts_made("a") == 1
    assert scheduler.running_ids == ["a"]


def test_mark_dispatched_rejects_unknown_task_and_bad_attempt() -> None:
    scheduler = DependencyScheduler([make_task("a")])
    with pytest.raises(KeyError):
        scheduler.mark_dispatched("ghost", 1, "sha")
    with pytest.raises(ValueError):
        scheduler.mark_dispatched("a", 0, "sha")
    assert scheduler.status("a") is TaskScheduleStatus.PENDING


def test_record_completion_rejects_unknown_task_and_bad_attempt() -> None:
    scheduler = DependencyScheduler([make_task("a")])
    with pytest.raises(KeyError):
        scheduler.record_merged("ghost", 1)
    with pytest.raises(ValueError):
        scheduler.record_failed("a", 0)


def test_duplicate_completion_is_idempotent_for_terminal_task() -> None:
    scheduler = DependencyScheduler([make_task("a"), make_task("b", ["a"])])
    scheduler.mark_dispatched("a", 1, "sha")
    assert scheduler.record_merged("a", 1) == CompletionResult(True, ("b",), ())
    assert scheduler.record_merged("a", 1) == CompletionResult(False, (), ())
    assert scheduler.record_failed("a", 1) == CompletionResult(False, (), ())
    assert scheduler.status("a") is TaskScheduleStatus.MERGED
    assert scheduler.status("b") is TaskScheduleStatus.PENDING
    assert scheduler.blocked_ids == []


def test_duplicate_completion_is_idempotent_after_retry() -> None:
    scheduler = DependencyScheduler([make_task("a")])
    scheduler.mark_dispatched("a", 1, "sha")
    assert scheduler.record_retry("a", 1).accepted
    assert scheduler.record_merged("a", 1) == CompletionResult(False, (), ())
    assert scheduler.status("a") is TaskScheduleStatus.PENDING


def test_completion_on_terminal_task_is_rejected_without_changes() -> None:
    scheduler = DependencyScheduler([make_task("a"), make_task("b", ["a"])])
    scheduler.mark_dispatched("a", 1, "sha")
    scheduler.record_failed("a", 1)
    assert scheduler.record_merged("b", 1) == CompletionResult(False, (), ())
    assert scheduler.status("b") is TaskScheduleStatus.BLOCKED
    assert scheduler.record_retry("a", 2) == CompletionResult(False, (), ())
    assert scheduler.status("a") is TaskScheduleStatus.FAILED


def test_failed_blocks_transitive_dependents_in_bfs_order() -> None:
    scheduler = DependencyScheduler([
        make_task("a"), make_task("b", ["a"]), make_task("c", ["b"]),
        make_task("d", ["a"]), make_task("free"),
    ])
    scheduler.mark_dispatched("a", 1, "sha")
    result = scheduler.record_failed("a", 1)
    assert result.accepted
    assert result.newly_blocked == ("b", "d", "c")
    assert scheduler.blocked_ids == ["b", "c", "d"]
    assert scheduler.blocked_blockers() == [
        "dependency blocked: b blocked by failed prerequisite a",
        "dependency blocked: c blocked by failed prerequisite a",
        "dependency blocked: d blocked by failed prerequisite a",
    ]
    assert ids(scheduler.ready()) == ["free"]


def test_unknown_blocks_transitive_dependents_with_unknown_cause() -> None:
    scheduler = DependencyScheduler([make_task("a"), make_task("b", ["a"]), make_task("c", ["b"])])
    scheduler.mark_dispatched("a", 1, "sha")
    result = scheduler.record_completion("a", 1, CompletionOutcome.UNKNOWN)
    assert result.newly_blocked == ("b", "c")
    assert scheduler.status("a") is TaskScheduleStatus.UNKNOWN
    assert scheduler.unknown_ids == ["a"]
    assert scheduler.blocked_blockers() == [
        "dependency blocked: b blocked by unknown prerequisite a",
        "dependency blocked: c blocked by unknown prerequisite a",
    ]
    assert scheduler.is_terminal


def test_blocked_blockers_use_dependency_prefix_only() -> None:
    scheduler = DependencyScheduler([make_task("a"), make_task("b", ["a"])])
    scheduler.mark_dispatched("a", 1, "sha")
    scheduler.record_unknown("a", 1)
    blockers = scheduler.blocked_blockers()
    assert blockers
    assert all(b.startswith(DEPENDENCY_BLOCKED_PREFIX) for b in blockers)
    assert all(not b.startswith("merge conflict") for b in blockers)


def test_status_lists_and_terminal_flag() -> None:
    scheduler = DependencyScheduler([
        make_task("a"), make_task("b", ["a"]), make_task("free"),
    ])
    scheduler.mark_dispatched("free", 1, "sha")
    assert scheduler.running_ids == ["free"]
    assert scheduler.pending_ids == ["a", "b"]
    assert not scheduler.is_terminal
    scheduler.mark_dispatched("a", 1, "sha-a")
    scheduler.record_failed("a", 1)
    assert scheduler.failed_ids == ["a"]
    assert scheduler.blocked_ids == ["b"]
    assert not scheduler.is_terminal
    scheduler.record_retry("free", 1)
    assert scheduler.is_terminal is False
    scheduler.mark_dispatched("free", 2, "sha-free-2")
    scheduler.record_merged("free", 2)
    assert scheduler.is_terminal
    assert scheduler.merged_ids == ["free"]


def test_introspection_unknown_ids_and_tasks_property() -> None:
    scheduler = DependencyScheduler([make_task("a")])
    assert ids(scheduler.tasks) == ["a"]
    assert scheduler.get_task("a").id == "a"
    assert scheduler.attempts_made("a") == 0
    for call in (scheduler.get_task, scheduler.status, scheduler.attempts_made):
        with pytest.raises(KeyError):
            call("ghost")
    scheduler.tasks.append(make_task("intruder"))
    assert ids(scheduler.tasks) == ["a"]


def test_add_task_valid_pending_and_immediately_ready() -> None:
    scheduler = DependencyScheduler([make_task("a")])
    assert scheduler.add_task(make_task("b", ["a"])) == ()
    assert ids(scheduler.tasks) == ["a", "b"]
    assert ids(scheduler.ready()) == ["a"]
    scheduler.mark_dispatched("a", 1, "sha-a")
    scheduler.record_merged("a", 1)
    assert scheduler.add_task(make_task("c", ["a"])) == ("c",)
    assert scheduler.add_task(make_task("root")) == ("root",)
    assert ids(scheduler.ready()) == ["b", "c", "root"]


def test_add_task_depending_on_failed_blocked_or_unknown_is_blocked() -> None:
    scheduler = DependencyScheduler(
        [make_task("a"), make_task("u")], already_failed=["ext-fail"]
    )
    scheduler.mark_dispatched("a", 1, "sha-a")
    scheduler.record_failed("a", 1)
    scheduler.mark_dispatched("u", 1, "sha-u")
    scheduler.record_unknown("u", 1)
    assert scheduler.add_task(make_task("b", ["a"])) == ()
    assert scheduler.add_task(make_task("c", ["b"])) == ()
    assert scheduler.add_task(make_task("d", ["ext-fail"])) == ()
    assert scheduler.add_task(make_task("e", ["u"])) == ()
    assert scheduler.blocked_ids == ["b", "c", "d", "e"]
    assert scheduler.blocked_blockers() == [
        "dependency blocked: b blocked by failed prerequisite a",
        "dependency blocked: c blocked by failed prerequisite a",
        "dependency blocked: d blocked by failed prerequisite ext-fail",
        "dependency blocked: e blocked by unknown prerequisite u",
    ]
    assert scheduler.ready() == []


def test_add_tasks_batch_ready_subset_and_internal_chain() -> None:
    scheduler = DependencyScheduler([make_task("a")], already_merged=["ext"])
    scheduler.mark_dispatched("a", 1, "sha-a")
    scheduler.record_merged("a", 1)
    ready = scheduler.add_tasks([
        make_task("b", ["a"]), make_task("c", ["b"]),
        make_task("d", ["ext"]), make_task("e", ["c"]),
    ])
    assert ready == ("b", "d")
    assert ids(scheduler.ready()) == ["b", "d"]
    assert ids(scheduler.tasks) == ["a", "b", "c", "d", "e"]


def test_add_tasks_batch_blocked_transitively_through_batch() -> None:
    scheduler = DependencyScheduler([], already_unknown=["ext"])
    ready = scheduler.add_tasks([make_task("a", ["ext"]), make_task("b", ["a"])])
    assert ready == ()
    assert scheduler.blocked_ids == ["a", "b"]
    assert scheduler.blocked_blockers() == [
        "dependency blocked: a blocked by unknown prerequisite ext",
        "dependency blocked: b blocked by unknown prerequisite ext",
    ]


def test_add_tasks_empty_batch_is_noop() -> None:
    scheduler = DependencyScheduler([make_task("a")])
    assert scheduler.add_tasks([]) == ()
    assert ids(scheduler.tasks) == ["a"]


def snapshot(scheduler: DependencyScheduler) -> tuple[object, ...]:
    return (
        ids(scheduler.tasks), scheduler.pending_ids, scheduler.running_ids,
        scheduler.merged_ids, scheduler.failed_ids, scheduler.blocked_ids,
        scheduler.unknown_ids, scheduler.blocked_blockers(),
    )


@pytest.mark.parametrize(
    "batch,error",
    [
        ([make_task("new"), make_task("a")], DuplicateTaskIdError),
        ([make_task("new"), make_task("new")], DuplicateTaskIdError),
        ([make_task("new", ["ghost"])], MissingDependencyError),
        ([make_task("x", ["y"]), make_task("y", ["x"])], DependencyCycleError),
        ([make_task("x", ["x"])], DependencyCycleError),
        ([make_task(" ")], InvalidTaskIdError),
        ([make_task("new", [" "])], InvalidTaskIdError),
    ],
)
def test_add_tasks_invalid_batch_rolls_back_atomically(batch, error) -> None:
    scheduler = DependencyScheduler([make_task("a"), make_task("b", ["a"])])
    scheduler.mark_dispatched("a", 1, "sha")
    before = snapshot(scheduler)
    with pytest.raises(error):
        scheduler.add_tasks(batch)
    assert snapshot(scheduler) == before
    assert scheduler.status("a") is TaskScheduleStatus.RUNNING
    assert scheduler.pinned_base_sha("a", 1) == "sha"


def test_add_task_invalid_single_rolls_back() -> None:
    scheduler = DependencyScheduler([make_task("a")])
    before = snapshot(scheduler)
    with pytest.raises(MissingDependencyError):
        scheduler.add_task(make_task("b", ["ghost"]))
    assert snapshot(scheduler) == before


def test_dispatch_of_non_pending_task_returns_false() -> None:
    scheduler = DependencyScheduler([make_task("a"), make_task("b", ["a"])])
    scheduler.mark_dispatched("a", 1, "sha")
    scheduler.record_failed("a", 1)
    assert scheduler.mark_dispatched("b", 1, "sha") is False
    assert scheduler.status("b") is TaskScheduleStatus.BLOCKED
    scheduler2 = DependencyScheduler([make_task("a")])
    scheduler2.mark_dispatched("a", 1, "sha")
    scheduler2.record_merged("a", 1)
    assert scheduler2.mark_dispatched("a", 1, "sha") is False


@pytest.mark.parametrize(
    "external_kwargs",
    [
        {"already_merged": ["ext"], "already_failed": ["ext"]},
        {"already_merged": ["ext"], "already_unknown": ["ext"]},
        {"already_failed": ["ext"], "already_unknown": ["ext"]},
        {
            "already_merged": ["ext"],
            "already_failed": ["ext"],
            "already_unknown": ["ext"],
        },
    ],
)
def test_overlapping_external_terminal_sets_raise_duplicate(external_kwargs) -> None:
    with pytest.raises(DuplicateTaskIdError) as caught:
        DependencyScheduler([make_task("a")], **external_kwargs)
    assert caught.value.task_ids == ("ext",)


def test_record_completion_rejects_never_dispatched_and_wrong_attempt() -> None:
    scheduler = DependencyScheduler([make_task("a"), make_task("b", ["a"])])
    assert scheduler.record_merged("a", 1) == CompletionResult(accepted=False)
    assert scheduler.status("a") is TaskScheduleStatus.PENDING
    assert scheduler.mark_dispatched("a", 1, "sha-a")
    assert scheduler.record_merged("a", 2) == CompletionResult(accepted=False)
    assert scheduler.record_failed("a", 99) == CompletionResult(accepted=False)
    assert scheduler.status("a") is TaskScheduleStatus.RUNNING
    assert scheduler.status("b") is TaskScheduleStatus.PENDING
    assert scheduler.blocked_ids == []
    assert scheduler.record_merged("a", 1).newly_ready == ("b",)


def test_can_accept_completion_only_when_running_dispatched_unprocessed() -> None:
    scheduler = DependencyScheduler([make_task("a"), make_task("b", ["a"])])
    assert scheduler.can_accept_completion("a", 1) is False
    assert scheduler.can_accept_completion("ghost", 1) is False
    assert scheduler.mark_dispatched("a", 1, "sha-a")
    assert scheduler.can_accept_completion("a", 1) is True
    assert scheduler.can_accept_completion("a", 2) is False
    assert scheduler.record_retry("a", 1).accepted
    assert scheduler.can_accept_completion("a", 1) is False
    assert scheduler.mark_dispatched("a", 2, "sha-a-2")
    assert scheduler.can_accept_completion("a", 1) is False
    assert scheduler.can_accept_completion("a", 2) is True
    assert scheduler.record_merged("a", 2).accepted
    assert scheduler.can_accept_completion("a", 2) is False


@pytest.mark.parametrize("bad_sha", ["", "   ", "\t\n"])
def test_mark_dispatched_rejects_blank_base_sha(bad_sha: str) -> None:
    scheduler = DependencyScheduler([make_task("a")])
    with pytest.raises(ValueError, match="base_sha must be non-empty"):
        scheduler.mark_dispatched("a", 1, bad_sha)
    assert scheduler.status("a") is TaskScheduleStatus.PENDING
    assert scheduler.pinned_base_sha("a", 1) is None


def test_mutating_returned_tasks_does_not_mutate_scheduler_state() -> None:
    scheduler = DependencyScheduler([make_task("a"), make_task("b", ["a"])])
    ready_task = scheduler.ready()[0]
    ready_task.status = "failed"
    ready_task.goal = "mutated"
    ready_task.dependencies.append("ghost")
    fetched = scheduler.get_task("a")
    assert fetched.status == "pending"
    assert fetched.goal == "g"
    assert fetched.dependencies == []
    fetched.status = "done"
    scheduler.tasks[0].goal = "mutated again"
    assert scheduler.get_task("a").status == "pending"
    assert scheduler.get_task("a").goal == "g"
    assert ids(scheduler.ready()) == ["a"]
    scheduler.mark_dispatched("a", 1, "sha-a")
    assert scheduler.record_merged("a", 1).newly_ready == ("b",)


def test_mutating_source_task_after_ingest_does_not_mutate_scheduler() -> None:
    source_a = make_task("a")
    source_b = make_task("b", ["a", "a"])
    scheduler = DependencyScheduler([source_a, source_b])
    source_a.status = "failed"
    source_a.goal = "mutated"
    source_b.dependencies.append("ghost")
    assert scheduler.get_task("a").status == "pending"
    assert scheduler.get_task("a").goal == "g"
    assert scheduler.get_task("b").dependencies == ["a"]
    assert ids(scheduler.ready()) == ["a"]


def test_validate_dependency_graph_lives_in_validation_module() -> None:
    assert DependencyGraphError.__module__ == "orchestrator.graph.dependency_validation"
    validate_dependency_graph([make_task("a")])
    with pytest.raises(DependencyCycleError):
        validate_dependency_graph([make_task("a", ["b"]), make_task("b", ["a"])])
