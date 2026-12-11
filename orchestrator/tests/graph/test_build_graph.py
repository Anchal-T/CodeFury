"""End-to-end tests for the Phase 2 StateGraph (plan §9):

Manager fans workers out via LangGraph Send, reviews reports, merges passing
branches, retries within caps, and provably terminates when the retry cap is
hit — the runaway-loop guard the plan demands.
"""

import asyncio
import json
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import pytest
from orchestrator.contracts import Report, Task
from orchestrator.execution.cli_runner import AgentCliRunner
from orchestrator.execution.executor import (
    ExecutionHandle,
    ExecutionOutcomeUnknownError,
    ExecutionRequest,
    ExecutionResult,
    ExecutionState,
)
from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.runner import RunnerResult
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.governance.retry_policy import RetryPolicy
from orchestrator.graph.build_graph import build_graph as _build_graph
from orchestrator.graph.decompose import StaticDecomposer
from orchestrator.memory.store import StateStore

FAKE_WORKER = Path(__file__).resolve().parents[2] / "scripts" / "fake_worker.py"
GRAPH_TIMEOUT_S = 90.0
EVENT_TIMEOUT_S = 30.0  # deadlock guard; full-suite load can exceed 10s


def build_graph(*, store, worktrees, runner, **kwargs):
    executor = LocalExecutor(
        worktrees=worktrees,
        runner=runner,
        repo_id=str(worktrees.repo_root.resolve()),
        worker_timeout_s=getattr(runner, "timeout", 1800.0),
    )
    return _build_graph(
        store=store,
        worktrees=worktrees,
        executor=executor,
        repo_id=executor.repo_id,
        base_sha_provider=worktrees.head_sha,
        worker_timeout_s=executor.worker_timeout_s,
        review_resolver=executor.resolve_review,
        **kwargs,
    )


def _git(args: list[str], cwd: Path) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, text=True, shell=False
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


@pytest.fixture()
def git_repo(tmp_path: Path, git_init) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    git_init(root)
    (root / "README.md").write_text("init\n", encoding="utf-8")
    _git(["add", "-A"], cwd=root)
    _git(["commit", "-m", "init"], cwd=root)
    return root


@pytest.fixture()
def store(tmp_path: Path) -> StateStore:
    s = StateStore(tmp_path / "data" / "orchestrator.db")
    s.init_schema()
    yield s
    s.close()


def make_parent() -> Task:
    return Task(
        id="m-1",
        parent_id=None,
        level=1,
        goal="ship two modules",
        deliverable="both modules exist",
        dependencies=[],
        status="pending",
        assigned_to=None,
    )


def _goal_and_task_id_from_prompt(prompt: str) -> tuple[str, str]:
    payload = prompt.split("Task (JSON):", 1)[1]
    data = json.loads(payload)
    return str(data["goal"]), str(data["id"])


class _InProcessRunner:
    """In-process ``Runner`` writing ``<goal>.txt`` per successful attempt.

    Records invocation count, task id, HEAD, and files present before any
    hook or write, so tests can prove the integration base a worker ran
    on. Hooks return a returncode override, or ``None`` for default
    success (the runner then writes the goal file itself).
    """

    timeout = 30.0

    def __init__(
        self, hooks: dict[str, Callable[[str, str, Path], int | None]] | None = None
    ) -> None:
        self._hooks = dict(hooks or {})
        self._lock = threading.Lock()
        self._counts: dict[str, int] = {}
        self._task_id_by_goal: dict[str, str] = {}
        self._files_before: dict[str, list[set[str]]] = {}
        self._head_before: dict[str, list[str]] = {}

    @property
    def total_calls(self) -> int:
        with self._lock:
            return sum(self._counts.values())

    def count(self, goal: str) -> int:
        with self._lock:
            return self._counts.get(goal, 0)

    def task_id_for(self, goal: str) -> str:
        with self._lock:
            return self._task_id_by_goal[goal]

    def files_before(self, goal: str) -> set[str]:
        with self._lock:
            return set(self._files_before[goal][0])

    def head_before(self, goal: str) -> str:
        with self._lock:
            return self._head_before[goal][0]

    def run(self, prompt: str, cwd: Path) -> RunnerResult:
        goal, task_id = _goal_and_task_id_from_prompt(prompt)
        files_before = {entry.name for entry in cwd.iterdir() if entry.is_file()}
        head_before = _git(["rev-parse", "HEAD"], cwd=cwd).strip()
        with self._lock:
            self._counts[goal] = self._counts.get(goal, 0) + 1
            self._task_id_by_goal[goal] = task_id
            self._files_before.setdefault(goal, []).append(files_before)
            self._head_before.setdefault(goal, []).append(head_before)
        hook = self._hooks.get(goal)
        returncode = hook(goal, task_id, cwd) if hook is not None else None
        if returncode is None:
            (cwd / f"{goal}.txt").write_text(f"{goal}\n", encoding="utf-8")
            returncode = 0
        return RunnerResult(
            returncode=returncode,
            stdout="ok" if returncode == 0 else "failed",
            stderr="",
            timed_out=False,
            duration_s=0.0,
        )


class _FixedDecomposer:
    """Decomposer returning pre-built tasks (for invalid-graph cases)."""

    def __init__(self, tasks: list[Task]) -> None:
        self._tasks = list(tasks)

    def decompose(self, task: Task, context: str = "") -> list[Task]:
        del task, context
        return list(self._tasks)


class _UnknownOutcomeExecutor:
    """Delegate to ``LocalExecutor`` but lose one goal's outcome on wait()."""

    def __init__(self, inner: LocalExecutor, *, unknown_goal: str) -> None:
        self._inner = inner
        self._unknown_goal = unknown_goal
        self._requests: dict[str, ExecutionRequest] = {}
        self._lock = threading.Lock()
        self.resolve_calls: list[tuple[str, int, bool]] = []

    def submit(self, request: ExecutionRequest) -> ExecutionHandle:
        handle = self._inner.submit(request)
        with self._lock:
            self._requests[handle.execution_id] = request
        return handle

    def status(self, handle: ExecutionHandle) -> ExecutionState:
        return self._inner.status(handle)

    def cancel(self, handle: ExecutionHandle) -> bool:
        return self._inner.cancel(handle)

    def wait(self, handle: ExecutionHandle) -> ExecutionResult:
        result = self._inner.wait(handle)
        with self._lock:
            request = self._requests.get(handle.execution_id)
        if request is not None:
            goal, _task_id = _goal_and_task_id_from_prompt(request.prompt)
            if goal == self._unknown_goal:
                raise ExecutionOutcomeUnknownError(
                    handle,
                    f"outcome unknown for {request.task_id}",
                    request=request,
                )
        return result

    def resolve_review(
        self, task_id: str, attempt: int, retry: bool = False, **_kwargs: object
    ) -> None:
        with self._lock:
            self.resolve_calls.append((task_id, attempt, retry))
        self._inner.resolve_review(task_id, attempt, retry)


def _make_child(
    parent_id: str,
    task_id: str,
    goal: str,
    *,
    dependencies: list[str] | None = None,
    status: Literal["pending", "done", "failed"] = "pending",
) -> Task:
    return Task(
        id=task_id,
        parent_id=parent_id,
        level=0,
        goal=goal,
        deliverable=goal,
        dependencies=list(dependencies or []),
        status=status,
        assigned_to=None,
    )


def _test_command(python_bin: str) -> list[str]:
    return [python_bin, "-c", "pass"]


def _run_graph(graph) -> dict:
    return asyncio.run(
        asyncio.wait_for(
            graph.ainvoke({"manager_task": make_parent().model_dump()}), GRAPH_TIMEOUT_S
        )
    )


def _task_ids_by_goal(store: StateStore) -> dict[str, str]:
    return {task.goal: task.id for task in store.tasks_by_parent("m-1")}


def _is_ancestor(ancestor: str, descendant: str, repo: Path) -> bool:
    proc = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        cwd=str(repo),
        capture_output=True,
        text=True,
        shell=False,
    )
    return proc.returncode == 0


def test_graph_merges_both_workers_end_to_end(
    git_repo: Path, store: StateStore, python_bin: str
) -> None:
    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    graph = build_graph(
        store=store,
        worktrees=worktrees,
        runner=AgentCliRunner(command=[python_bin, str(FAKE_WORKER)]),
        decomposer=StaticDecomposer(["add module one", "add module two"]),
        retry_policy=RetryPolicy(max_worker_retries=2, max_manager_escalations=1),
        test_command=[python_bin, "-c", "print('tests ok')"],
        max_workers=2,
    )
    store.save_task(make_parent())

    result = asyncio.run(
        asyncio.wait_for(
            graph.ainvoke({"manager_task": make_parent().model_dump()}), GRAPH_TIMEOUT_S
        )
    )

    assert result["final_status"] == "review"
    assert len(result["merged"]) == 2
    assert len(list(git_repo.glob("module_*.py"))) == 2
    assert result["attempts"] == {tid: 1 for tid in result["attempts"]}

    workers = [
        t
        for t in store.connection().execute("SELECT payload FROM tasks WHERE level = 0")
    ]
    assert len(workers) == 2
    for row in workers:
        task = Task.model_validate_json(row["payload"])
        assert task.parent_id == "m-1"
    worker_reports = (
        store.connection()
        .execute("SELECT COUNT(*) FROM reports WHERE agent LIKE 'worker:%'")
        .fetchone()[0]
    )
    manager_reports = (
        store.connection()
        .execute("SELECT COUNT(*) FROM reports WHERE agent = 'manager:m-1'")
        .fetchone()[0]
    )
    assert worker_reports == 2
    assert manager_reports == 1
    assert store.get_task("m-1").status == "review"


def test_graph_emits_manager_result_summary(
    git_repo: Path, store: StateStore, python_bin: str
) -> None:
    """Phase 3 nesting contract: the manager graph reports one structured
    result so a Domain Lead can attribute outcomes per manager."""
    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    graph = build_graph(
        store=store,
        worktrees=worktrees,
        runner=AgentCliRunner(command=[python_bin, str(FAKE_WORKER)]),
        decomposer=StaticDecomposer(["add module one"]),
        retry_policy=RetryPolicy(max_worker_retries=2, max_manager_escalations=1),
        test_command=[python_bin, "-c", "print('tests ok')"],
        max_workers=2,
    )
    store.save_task(make_parent())

    result = asyncio.run(
        asyncio.wait_for(
            graph.ainvoke({"manager_task": make_parent().model_dump()}), GRAPH_TIMEOUT_S
        )
    )

    results = result["manager_results"]
    assert len(results) == 1
    entry = results[0]
    assert entry["task_id"] == "m-1"
    assert entry["final_status"] == "review"
    assert len(entry["merged"]) == 1
    assert entry["blockers"] == []
    assert set(entry["attempts"].values()) == {1}


def test_retry_cap_stops_runaway_loops(
    git_repo: Path, store: StateStore, python_bin: str
) -> None:
    """An always-failing worker gets exactly max_worker_retries + 1 attempts,
    then the graph terminates with a failed parent — never an infinite loop."""
    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    failing_runner = AgentCliRunner(command=[python_bin, "-c", "raise SystemExit(1)"])
    graph = build_graph(
        store=store,
        worktrees=worktrees,
        runner=failing_runner,
        decomposer=StaticDecomposer(["impossible task"]),
        retry_policy=RetryPolicy(max_worker_retries=2, max_manager_escalations=1),
        test_command=[python_bin, "-c", "print('tests ok')"],
        max_workers=2,
    )
    store.save_task(make_parent())

    result = asyncio.run(
        asyncio.wait_for(
            graph.ainvoke({"manager_task": make_parent().model_dump()}), GRAPH_TIMEOUT_S
        )
    )

    assert result["final_status"] == "failed"
    assert list(result["attempts"].values()) == [3]  # initial + 2 retries, then STOP
    assert result["merged"] == []
    assert any("exhausted" in b for b in result["blockers"])
    assert store.get_task("m-1").status == "failed"
    worker_reports = (
        store.connection()
        .execute("SELECT COUNT(*) FROM reports WHERE agent LIKE 'worker:%'")
        .fetchone()[0]
    )
    assert worker_reports == 3  # one report per attempt, no more


def test_empty_decomposition_fails_fast(
    git_repo: Path, store: StateStore, python_bin: str
) -> None:
    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    graph = build_graph(
        store=store,
        worktrees=worktrees,
        runner=AgentCliRunner(command=[python_bin, "-c", "pass"]),
        decomposer=StaticDecomposer([]),
        retry_policy=RetryPolicy(max_worker_retries=2, max_manager_escalations=1),
        test_command=[python_bin, "-c", "print('tests ok')"],
        max_workers=2,
    )
    store.save_task(make_parent())

    result = asyncio.run(
        asyncio.wait_for(
            graph.ainvoke({"manager_task": make_parent().model_dump()}), GRAPH_TIMEOUT_S
        )
    )

    assert result["final_status"] == "failed"
    assert any("no sub-tasks" in b for b in result["blockers"])
    assert result["merged"] == []


def test_diamond_dag_runs_gamma_and_delta_on_verified_bases(
    git_repo: Path, store: StateStore, python_bin: str
) -> None:
    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    runner = _InProcessRunner()
    graph = build_graph(
        store=store,
        worktrees=worktrees,
        runner=runner,
        decomposer=StaticDecomposer(
            ["alpha", "beta", "gamma", "delta"],
            dependencies=[[], [], [0, 1], [2]],
        ),
        retry_policy=RetryPolicy(max_worker_retries=1, max_manager_escalations=1),
        test_command=_test_command(python_bin),
        max_workers=2,
    )
    store.save_task(make_parent())

    result = _run_graph(graph)

    assert result["final_status"] == "review"
    assert len(result["merged"]) == 4
    assert set(result["merged"]) == {
        runner.task_id_for(goal) for goal in ("alpha", "beta", "gamma", "delta")
    }
    for goal in ("alpha", "beta", "gamma", "delta"):
        assert (git_repo / f"{goal}.txt").is_file()

    gamma_files = runner.files_before("gamma")
    assert {"alpha.txt", "beta.txt"} <= gamma_files
    assert "gamma.txt" not in gamma_files
    assert "gamma.txt" in runner.files_before("delta")

    gamma_base = runner.head_before("gamma")
    assert _is_ancestor(
        worktrees.branch_tip(runner.task_id_for("alpha")), gamma_base, git_repo
    )
    assert _is_ancestor(
        worktrees.branch_tip(runner.task_id_for("beta")), gamma_base, git_repo
    )
    assert _is_ancestor(
        worktrees.branch_tip(runner.task_id_for("gamma")),
        runner.head_before("delta"),
        git_repo,
    )


def test_dependent_progresses_while_independent_worker_still_running(
    git_repo: Path, store: StateStore, python_bin: str
) -> None:
    slow_started = threading.Event()
    slow_release = threading.Event()
    slow_done = threading.Event()
    dep_c_observations: dict[str, bool] = {}

    def slow_b_hook(_goal: str, _task_id: str, _cwd: Path) -> None:
        slow_started.set()
        assert slow_release.wait(EVENT_TIMEOUT_S)
        slow_done.set()
        return None

    def dep_c_hook(_goal: str, _task_id: str, cwd: Path) -> None:
        dep_c_observations["saw_fast_a"] = (cwd / "fast_a.txt").is_file()
        dep_c_observations["slow_done"] = slow_done.is_set()
        slow_release.set()
        return None

    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    runner = _InProcessRunner(hooks={"slow_b": slow_b_hook, "dep_c": dep_c_hook})
    graph = build_graph(
        store=store,
        worktrees=worktrees,
        runner=runner,
        decomposer=StaticDecomposer(
            ["fast_a", "slow_b", "dep_c"], dependencies=[[], [], [0]]
        ),
        retry_policy=RetryPolicy(max_worker_retries=1, max_manager_escalations=1),
        test_command=_test_command(python_bin),
        max_workers=2,
    )
    store.save_task(make_parent())

    result = _run_graph(graph)

    assert result["final_status"] == "review"
    assert len(result["merged"]) == 3
    assert slow_started.is_set()
    assert slow_done.is_set()
    assert dep_c_observations == {"saw_fast_a": True, "slow_done": False}
    assert "fast_a.txt" in runner.files_before("dep_c")
    assert "slow_b.txt" not in runner.files_before("dep_c")
    for goal in ("fast_a", "slow_b", "dep_c"):
        assert (git_repo / f"{goal}.txt").is_file()


@pytest.mark.parametrize("case", ["blank", "duplicate", "missing", "cycle"])
def test_invalid_dependency_graph_fails_fast_without_dispatch(
    case: str, git_repo: Path, store: StateStore, python_bin: str
) -> None:
    if case == "blank":
        children = [_make_child("m-1", "  ", "blank_goal")]
    elif case == "duplicate":
        children = [
            _make_child("m-1", "dup", "goal_one"),
            _make_child("m-1", "dup", "goal_two"),
        ]
    elif case == "missing":
        children = [
            _make_child("m-1", "task-a", "goal_a", dependencies=["missing-id"])
        ]
    else:
        children = [
            _make_child("m-1", "cycle-a", "goal_a", dependencies=["cycle-b"]),
            _make_child("m-1", "cycle-b", "goal_b", dependencies=["cycle-a"]),
        ]

    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    runner = _InProcessRunner()
    graph = build_graph(
        store=store,
        worktrees=worktrees,
        runner=runner,
        decomposer=_FixedDecomposer(children),
        retry_policy=RetryPolicy(max_worker_retries=1, max_manager_escalations=1),
        test_command=_test_command(python_bin),
        max_workers=2,
    )
    store.save_task(make_parent())

    result = _run_graph(graph)

    assert result["final_status"] == "failed"
    assert result["merged"] == []
    assert result["reports"] == []
    assert runner.total_calls == 0
    assert store.tasks_by_parent("m-1") == []
    assert any("invalid task dependency graph" in b for b in result["blockers"])


def test_failed_prerequisite_blocks_dependents_without_dispatch(
    git_repo: Path, store: StateStore, python_bin: str
) -> None:
    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    runner = _InProcessRunner(hooks={"fail_a": lambda *_args: 1})
    graph = build_graph(
        store=store,
        worktrees=worktrees,
        runner=runner,
        decomposer=StaticDecomposer(
            ["fail_a", "ok_b", "dep_c", "dep_d"],
            dependencies=[[], [], [0], [2]],
        ),
        retry_policy=RetryPolicy(max_worker_retries=1, max_manager_escalations=1),
        test_command=_test_command(python_bin),
        max_workers=2,
    )
    store.save_task(make_parent())

    result = _run_graph(graph)

    task_ids = _task_ids_by_goal(store)
    assert runner.count("fail_a") == 2
    assert runner.count("ok_b") == 1
    assert runner.count("dep_c") == 0
    assert runner.count("dep_d") == 0
    assert (git_repo / "ok_b.txt").is_file()
    assert task_ids["dep_c"] in result["blocked"]
    assert task_ids["dep_d"] in result["blocked"]
    assert task_ids["dep_c"] not in result["attempts"]
    assert task_ids["dep_d"] not in result["attempts"]
    assert result["final_status"] == "failed"
    assert any("dependency blocked" in b for b in result["blockers"])
    blocked_reports = store.connection().execute(
        "SELECT COUNT(*) FROM reports WHERE task_id IN (?, ?)",
        (task_ids["dep_c"], task_ids["dep_d"]),
    ).fetchone()[0]
    assert blocked_reports == 0


def test_unknown_outcome_blocks_dependent_without_review_resolution(
    git_repo: Path, store: StateStore, python_bin: str
) -> None:
    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    runner = _InProcessRunner()
    inner = LocalExecutor(
        worktrees=worktrees,
        runner=runner,
        repo_id=str(worktrees.repo_root.resolve()),
        worker_timeout_s=runner.timeout,
    )
    executor = _UnknownOutcomeExecutor(inner, unknown_goal="unknown_a")
    graph = _build_graph(
        store=store,
        worktrees=worktrees,
        executor=executor,
        repo_id=inner.repo_id,
        base_sha_provider=worktrees.head_sha,
        worker_timeout_s=inner.worker_timeout_s,
        decomposer=StaticDecomposer(
            ["unknown_a", "ok_b", "dep_c"], dependencies=[[], [], [0]]
        ),
        retry_policy=RetryPolicy(max_worker_retries=1, max_manager_escalations=1),
        test_command=_test_command(python_bin),
        max_workers=2,
        review_resolver=executor.resolve_review,
    )
    store.save_task(make_parent())

    result = _run_graph(graph)

    task_ids = _task_ids_by_goal(store)
    assert result["final_status"] == "failed"
    assert runner.count("unknown_a") == 1
    assert runner.count("ok_b") == 1
    assert runner.count("dep_c") == 0
    assert (git_repo / "ok_b.txt").is_file()
    assert task_ids["dep_c"] in result["blocked"]
    assert all(
        task_id != task_ids["unknown_a"]
        for task_id, _attempt, _retry in executor.resolve_calls
    )
    assert any("outcome unknown" in b for b in result["blockers"])


def test_dynamic_insertion_mid_run_merges_dependent_and_rejects_invalid(
    git_repo: Path, store: StateStore, python_bin: str
) -> None:
    slow_started = threading.Event()
    slow_release = threading.Event()
    slow_done = threading.Event()
    fast_merged = threading.Event()
    dyn_started = threading.Event()
    dyn_observations: dict[str, bool] = {}

    def slow_b_hook(_goal: str, _task_id: str, _cwd: Path) -> None:
        slow_started.set()
        assert slow_release.wait(EVENT_TIMEOUT_S)
        slow_done.set()
        return None

    def dyn_ok_hook(_goal: str, _task_id: str, _cwd: Path) -> None:
        dyn_observations["slow_done"] = slow_done.is_set()
        dyn_started.set()
        return None

    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    runner = _InProcessRunner(
        hooks={"slow_b": slow_b_hook, "dyn_ok": dyn_ok_hook}
    )
    inner = LocalExecutor(
        worktrees=worktrees,
        runner=runner,
        repo_id=str(worktrees.repo_root.resolve()),
        worker_timeout_s=runner.timeout,
    )

    async def scenario() -> dict:
        queue: asyncio.Queue[Task | None] = asyncio.Queue()

        def resolve_review(task_id: str, attempt: int, retry: bool = False) -> None:
            inner.resolve_review(task_id, attempt, retry)
            task = store.get_task(task_id)
            if task is not None and task.goal == "fast_a":
                fast_merged.set()

        graph = _build_graph(
            store=store,
            worktrees=worktrees,
            executor=inner,
            repo_id=inner.repo_id,
            base_sha_provider=worktrees.head_sha,
            worker_timeout_s=inner.worker_timeout_s,
            decomposer=StaticDecomposer(["fast_a", "slow_b"]),
            retry_policy=RetryPolicy(max_worker_retries=1, max_manager_escalations=1),
            test_command=_test_command(python_bin),
            max_workers=2,
            review_resolver=resolve_review,
            dynamic_tasks=queue,
        )
        store.save_task(make_parent())
        graph_task = asyncio.create_task(
            graph.ainvoke({"manager_task": make_parent().model_dump()})
        )
        try:
            assert await asyncio.to_thread(slow_started.wait, EVENT_TIMEOUT_S)
            assert await asyncio.to_thread(fast_merged.wait, EVENT_TIMEOUT_S)
            queue.put_nowait(
                Task(
                    id="dyn-ok-1",
                    parent_id="m-1",
                    level=0,
                    goal="dyn_ok",
                    deliverable="dyn_ok",
                    dependencies=[runner.task_id_for("fast_a")],
                    status="pending",
                )
            )
            queue.put_nowait(
                Task(
                    id="dyn-bad-1",
                    parent_id="m-1",
                    level=0,
                    goal="dyn_bad",
                    deliverable="dyn_bad",
                    dependencies=["missing-id"],
                    status="pending",
                )
            )
            assert await asyncio.to_thread(dyn_started.wait, EVENT_TIMEOUT_S)
        finally:
            slow_release.set()
        return await asyncio.wait_for(graph_task, GRAPH_TIMEOUT_S)

    result = asyncio.run(scenario())

    assert (git_repo / "dyn_ok.txt").is_file()
    assert "fast_a.txt" in runner.files_before("dyn_ok")
    assert "slow_b.txt" not in runner.files_before("dyn_ok")
    assert dyn_observations["slow_done"] is False
    assert runner.count("dyn_ok") == 1
    assert runner.count("dyn_bad") == 0
    assert "dyn-ok-1" in result["merged"]
    assert any(
        "dynamic task insertion rejected" in b and "dyn-bad-1" in b
        for b in result["blockers"]
    )


def test_persisted_crash_resume_never_redispatches_done_child(
    git_repo: Path, store: StateStore, python_bin: str
) -> None:
    (git_repo / "a.txt").write_text("a\n", encoding="utf-8")
    _git(["add", "a.txt"], cwd=git_repo)
    _git(["commit", "-m", "child a"], cwd=git_repo)
    a_commit = _git(["rev-parse", "HEAD"], cwd=git_repo).strip()

    store.save_task(make_parent())
    store.save_task(_make_child("m-1", "child-a", "a", status="done"))
    store.save_task(
        _make_child("m-1", "child-b", "b", dependencies=["child-a"])
    )

    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    runner = _InProcessRunner()
    graph = build_graph(
        store=store,
        worktrees=worktrees,
        runner=runner,
        decomposer=StaticDecomposer(["minted-should-not-run"]),
        retry_policy=RetryPolicy(max_worker_retries=1, max_manager_escalations=1),
        test_command=_test_command(python_bin),
        max_workers=2,
    )

    result = _run_graph(graph)

    assert result["final_status"] == "review"
    assert runner.count("a") == 0
    assert runner.count("b") == 1
    assert runner.total_calls == 1
    assert "a.txt" in runner.files_before("b")
    assert runner.head_before("b") == a_commit
    assert (git_repo / "b.txt").is_file()
    assert len(store.tasks_by_parent("m-1")) == 2


def test_resume_surfaces_persisted_blockers_of_terminally_failed_child(
    git_repo: Path, store: StateStore, python_bin: str
) -> None:
    # Terminal failure = durable completion event with outcome "failed"
    # (a manager decision), not merely a worker attempt's failed status.
    store.save_task(make_parent())
    store.save_task(
        _make_child("m-1", "child-failed", "fail_goal", status="failed")
    )
    assert store.record_dispatch_attempt(
        "child-failed", 1, _git(["rev-parse", "HEAD"], cwd=git_repo).strip()
    )
    store.save_report(
        Report(
            task_id="child-failed",
            agent="worker:child-failed",
            summary="attempt failed",
            tests_passed=False,
            tokens_used=1,
            blockers=["tests failed in worktree: alpha"],
        )
    )
    assert store.record_completion_event("child-failed", 1, "failed")

    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    runner = _InProcessRunner()
    graph = build_graph(
        store=store,
        worktrees=worktrees,
        runner=runner,
        decomposer=StaticDecomposer(["minted-should-not-run"]),
        retry_policy=RetryPolicy(max_worker_retries=1, max_manager_escalations=1),
        test_command=_test_command(python_bin),
        max_workers=2,
    )

    result = _run_graph(graph)

    assert runner.total_calls == 0
    assert result["final_status"] == "failed"
    assert any(
        "tests failed in worktree: alpha" in b for b in result["blockers"]
    )
    parent_report = store.latest_report("m-1")
    assert parent_report is not None
    assert any(
        "tests failed in worktree: alpha" in b for b in parent_report.blockers
    )


def test_resume_done_child_wins_over_stale_unknown_event(
    git_repo: Path, store: StateStore, python_bin: str
) -> None:
    store.save_task(make_parent())
    store.save_task(_make_child("m-1", "child-a", "a", status="done"))
    store.save_task(
        _make_child("m-1", "child-b", "b", dependencies=["child-a"])
    )
    assert store.record_completion_event("child-a", 1, "unknown")

    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    runner = _InProcessRunner()
    graph = build_graph(
        store=store,
        worktrees=worktrees,
        runner=runner,
        decomposer=StaticDecomposer(["minted-should-not-run"]),
        retry_policy=RetryPolicy(max_worker_retries=1, max_manager_escalations=1),
        test_command=_test_command(python_bin),
        max_workers=2,
    )

    result = _run_graph(graph)

    assert result["final_status"] == "review"
    assert runner.count("a") == 0
    assert runner.count("b") == 1
    assert "child-b" in result["merged"]
    assert not any(
        "child-a" in b and "outcome unknown" in b for b in result["blockers"]
    )


def test_reinvoking_finalized_parent_does_not_append_duplicate_report(
    git_repo: Path, store: StateStore, python_bin: str
) -> None:
    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    runner = _InProcessRunner()
    graph = build_graph(
        store=store,
        worktrees=worktrees,
        runner=runner,
        decomposer=StaticDecomposer(["only_goal"]),
        retry_policy=RetryPolicy(max_worker_retries=1, max_manager_escalations=1),
        test_command=_test_command(python_bin),
        max_workers=2,
    )
    store.save_task(make_parent())

    def manager_report_count() -> int:
        return store.connection().execute(
            "SELECT COUNT(*) FROM reports WHERE agent = 'manager:m-1'"
        ).fetchone()[0]

    first = _run_graph(graph)
    assert first["final_status"] == "review"
    assert manager_report_count() == 1

    second = _run_graph(graph)

    assert second["final_status"] == "review"
    assert len(second["merged"]) == 1
    assert runner.count("only_goal") == 1
    assert manager_report_count() == 1


def test_resume_recovers_unreviewed_failing_report_and_retries(
    git_repo: Path, store: StateStore, python_bin: str
) -> None:
    # Worker persisted a failing attempt-1 report (task status "failed")
    # but the manager crashed before review: no completion event exists,
    # so the report must be reviewed (retry), not treated as terminal.
    head = _git(["rev-parse", "HEAD"], cwd=git_repo).strip()
    store.save_task(make_parent())
    store.save_task(
        _make_child("m-1", "child-a", "alpha", status="failed")
    )
    store.save_task(
        _make_child("m-1", "child-c", "gamma", dependencies=["child-a"])
    )
    assert store.record_dispatch_attempt("child-a", 1, head)
    store.save_report(
        Report(
            task_id="child-a",
            agent="worker:child-a",
            summary="attempt failed",
            tests_passed=False,
            tokens_used=1,
            blockers=["tests failed in worktree"],
        )
    )

    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    runner = _InProcessRunner()
    graph = build_graph(
        store=store,
        worktrees=worktrees,
        runner=runner,
        decomposer=StaticDecomposer(["minted-should-not-run"]),
        retry_policy=RetryPolicy(max_worker_retries=2, max_manager_escalations=1),
        test_command=_test_command(python_bin),
        max_workers=2,
    )

    result = _run_graph(graph)

    assert result["final_status"] == "review"
    assert runner.count("alpha") == 1
    assert runner.count("gamma") == 1
    assert (git_repo / "alpha.txt").is_file()
    assert (git_repo / "gamma.txt").is_file()
    assert set(result["merged"]) == {"child-a", "child-c"}
    assert result["blocked"] == []


def test_resume_recovers_unreviewed_passing_report_without_rerun(
    git_repo: Path, store: StateStore, python_bin: str
) -> None:
    # Worker persisted a passing attempt-1 report (task status "review")
    # but the manager crashed before review/merge: resume must review and
    # merge that report, never re-dispatch the worker as attempt 2.
    head = _git(["rev-parse", "HEAD"], cwd=git_repo).strip()
    seeding_worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    child_path = seeding_worktrees.create("child-a", head)
    (child_path / "alpha.txt").write_text("alpha\n", encoding="utf-8")
    assert seeding_worktrees.commit("child-a", "worker(child-a): alpha")
    a_commit = seeding_worktrees.branch_tip("child-a")

    store.save_task(make_parent())
    store.save_task(
        _make_child("m-1", "child-a", "alpha", status="review")
    )
    store.save_task(
        _make_child("m-1", "child-c", "gamma", dependencies=["child-a"])
    )
    assert store.record_dispatch_attempt("child-a", 1, head)
    store.save_report(
        Report(
            task_id="child-a",
            agent="worker:child-a",
            summary="done",
            diff_ref="child-a",
            commit_sha=a_commit,
            tests_passed=True,
            tokens_used=1,
            blockers=[],
        )
    )

    worktrees = WorktreeManager(git_repo, git_repo / "workspaces")
    runner = _InProcessRunner()
    graph = build_graph(
        store=store,
        worktrees=worktrees,
        runner=runner,
        decomposer=StaticDecomposer(["minted-should-not-run"]),
        retry_policy=RetryPolicy(max_worker_retries=2, max_manager_escalations=1),
        test_command=_test_command(python_bin),
        max_workers=2,
    )

    result = _run_graph(graph)

    assert result["final_status"] == "review"
    assert runner.count("alpha") == 0
    assert runner.count("gamma") == 1
    assert "alpha.txt" in runner.files_before("gamma")
    assert set(result["merged"]) == {"child-a", "child-c"}
