"""Real Git, supervisor, HTTP and Moto S3. Only kubectl/scheduling are simulated."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace

import pytest
from kubernetes_test_support import FakeClient
from local_executor_support import _git, make_request
from test_s3_artifacts import Pod, shared, worker_http  # noqa: F401

from orchestrator.config_models import KubernetesRuntimeConfig, WorkerNodeConfig
from orchestrator.contracts import Task
from orchestrator.execution.artifacts import ArtifactError
from orchestrator.execution.base_git_bundle import has_git_commit
from orchestrator.execution.distributed_executor import DistributedExecutor
from orchestrator.execution.executor import (
    ExecutionConflictError,
    ExecutionOutcomeUnknownError,
)
from orchestrator.execution.kubernetes_runtime import KubernetesRuntime
from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.s3_artifacts import StorageUnavailable
from orchestrator.execution.worktree_manager import WorktreeManager
from orchestrator.governance.retry_policy import RetryPolicy
from orchestrator.graph.build_graph import build_graph
from orchestrator.graph.decompose import StaticDecomposer
from orchestrator.memory.store import StateStore


class FreshPods(Pod):
    """Run the shipped unpack script on a new directory per simulated Pod."""

    def __init__(self, root, store):
        super().__init__(root, store)
        self.nodes = root

    def cp_to_pod(self, pod, local_path, remote_path, **kwargs):
        super().cp_to_pod(pod, local_path, remote_path, **kwargs)
        self.root = self.nodes / pod
        self.root.mkdir()
        shutil.copyfile(local_path, self.root / "base.bundle")

    def exec(self, pod, argv, **kwargs):
        if list(argv[:2]) == ["python", "-"]:
            return subprocess.run(
                [
                    sys.executable,
                    "-",
                    str(self.root / "base.bundle"),
                    argv[3],
                    str(self.root / "pod"),
                ],
                env={**os.environ, "GIT_CONFIG_GLOBAL": str(self.root / ".gitconfig")},
                input=kwargs["input_bytes"],
                capture_output=True,
                check=False,
                timeout=10,
            )
        return super().exec(pod, argv, **kwargs)

    def delete(self, *args, **kwargs):
        return FakeClient.delete(self, *args, **kwargs)


class BlockThenFinish:
    timeout = 10.0

    def build_args(self, prompt):
        script = """
import os, sys, subprocess
from pathlib import Path
assert not any(k.startswith(('AWS_', 'CODEFURY_S3')) for k in os.environ)
if Path('BLOCKED.md').exists():
    assert Path('first').read_text() == 'partial'
    sha = subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()
    assert 'Code/task checkpoint only; no conversation restored' in sys.argv[1]
    assert sha in sys.argv[1]
    Path('resumed-at').write_text(sha)
    Path('BLOCKED.md').unlink()
else:
    Path('first').write_text('partial')
    Path('BLOCKED.md').write_text('waiting')
    print('raw-log-marker')
"""
        return [sys.executable, "-c", script, prompt]


@pytest.fixture
def portable(shared, tmp_path, git_init):  # noqa: F811
    store, artifacts = shared
    repo = tmp_path / "manager"
    git_init(repo)
    _git(["commit", "--allow-empty", "-m", "seed"], repo)
    _git(["clone", "--no-hardlinks", str(repo), "worker"], tmp_path)
    manager = WorktreeManager(repo, tmp_path / "reviews")
    pods = FreshPods(tmp_path, store)
    trees = WorktreeManager(tmp_path / "worker", tmp_path / "workspaces")

    def start():
        runtime = KubernetesRuntime(
            kubernetes_config=KubernetesRuntimeConfig(
                context="test", namespace="test-ns"
            ),
            client=pods,
        )
        return LocalExecutor(
            worktrees=trees,
            runner=BlockThenFinish(),
            runtime=runtime,
            repo_id=str(repo),
            execution_store=store,
            shared_artifacts=artifacts,
        )

    return start, pods, manager


@pytest.mark.parametrize("retries", [0, 1])
def test_manager_review_controls_checkpoint_restart(
    shared,  # noqa: F811
    portable,
    tmp_path,
    retries,
):
    store, artifacts = shared
    start, pods, manager = portable
    parent = Task(
        id="root",
        parent_id=None,
        level=1,
        goal="finish",
        deliverable="file",
        status="pending",
    )
    with (
        start() as service,
        worker_http(service) as http,
        DistributedExecutor(
            nodes=(WorkerNodeConfig("node", str(http.base_url)),),
            worktrees=manager,
            repo_id=str(manager.repo_root),
            runtime="kubernetes",
            assignment_db=tmp_path / "assignments.db",
            worker_timeout_s=10,
            poll_interval_s=0.02,
        ) as executor,
        StateStore(tmp_path / "tasks.db") as state,
    ):
        state.init_schema()
        graph = build_graph(
            store=state,
            worktrees=manager,
            executor=executor,
            repo_id=executor.repo_id,
            base_sha_provider=manager.head_sha,
            worker_timeout_s=10,
            decomposer=StaticDecomposer(["finish this file"]),
            retry_policy=RetryPolicy(max_worker_retries=retries),
            test_command=[sys.executable, "-c", "pass"],
            review_resolver=executor.resolve_review,
        )
        result = asyncio.run(graph.ainvoke({"manager_task": parent.model_dump()}))
        rows = store.executions()
        assert len(rows) == pods.invocations == retries + 1, result["blockers"]
        first = rows[0]
        assert first.result.blocked_marker and not first.cleanup_pending
        metadata = artifacts.checkpoint(first.execution_id)
        assert b"raw-log-marker" not in metadata and b"finish this file" not in metadata
        checkpoint = json.loads(metadata)
        assert checkpoint["task_id"] == first.request.task_id
        assert checkpoint["attempt"] == 1
        assert checkpoint["commit_sha"] == first.result.commit_sha
        assert checkpoint["bundle"] == "result.bundle"
        _, bundle = artifacts.read(first.execution_id)
        assert checkpoint["bundle_sha256"] == hashlib.sha256(bundle).hexdigest()
        assert store.review_decision(
            executor.repo_id, first.request.task_id, 1
        ) == bool(retries)
        assert not pods.list("Job") and not pods.list("Pod")
        if retries:
            assert rows[1].request.base_sha == first.result.commit_sha
            assert len({name for name, _, _ in pods.cp_to_calls}) == 2
            assert result["merged"] == [first.request.task_id], result["blockers"]
            assert (
                manager.repo_root / "resumed-at"
            ).read_text() == first.result.commit_sha
            assert (manager.repo_root / "first").read_text() == "partial"
            assert not (manager.repo_root / "BLOCKED.md").exists()
            assert artifacts.checkpoint(rows[1].execution_id) is None
        else:
            assert result["failed"] == [first.request.task_id]
            with pytest.raises(ExecutionConflictError):
                service.submit(
                    replace(first.request, attempt=2, base_sha=first.result.commit_sha)
                )


def test_resume_requires_exact_checkpoint_and_restores_lost_tip(
    shared,  # noqa: F811
    portable,
    tmp_path,
    monkeypatch,
):
    store, artifacts = shared
    start, pods, manager = portable
    request = make_request(manager)
    with start() as first:
        handle = first.submit(request)
        blocked = first.wait(handle)
        assert blocked.blocked_marker, blocked.error
        retry = replace(request, attempt=2, base_sha=blocked.commit_sha)
        with pytest.raises(ExecutionConflictError):
            first.submit(retry)
        first.resolve_review(request.task_id, 1, True)
        with pytest.raises(ExecutionConflictError):
            first.submit(replace(retry, base_sha=request.base_sha))
        with pytest.raises(ExecutionConflictError):
            first.submit(replace(retry, attempt=3))
        data = artifacts.checkpoint(handle.execution_id)
        with pytest.raises(ArtifactError):
            artifacts.publish_checkpoint(handle.execution_id, b"conflict")
        with monkeypatch.context() as patch:
            other_task = data.replace(b"task-1", b"task-2")
            patch.setattr(artifacts, "checkpoint", lambda _: other_task)
            with pytest.raises(ExecutionConflictError):
                first.submit(retry)
        with monkeypatch.context() as patch:
            patch.setattr(artifacts, "read", lambda _: (blocked, b"broken bundle"))
            with pytest.raises(ExecutionConflictError):
                first.submit(retry)
        assert pods.invocations == 1
        assert store.get_attempt(request.repo_id, request.task_id, 2) is None

    # Leave no local object at the checkpoint SHA. Keep the controller's
    # durable identity and reseed only the trusted Git base at its bound path.
    (tmp_path / "worker").rename(tmp_path / "offline")
    (tmp_path / "workspaces").rename(tmp_path / "old-workspaces")
    _git(["clone", "--no-hardlinks", str(manager.repo_root), "worker"], tmp_path)
    assert not has_git_commit(tmp_path / "worker", blocked.commit_sha)
    with start() as second:
        resumed = second.submit(retry)
        assert second.submit(retry) == resumed
        result = second.wait(resumed)
        assert result.state == "succeeded", result.error
        assert (
            _git(["show", f"{result.commit_sha}:resumed-at"], tmp_path / "worker")
            == blocked.commit_sha
        )
        assert pods.invocations == 2


def test_interrupted_checkpoint_write_retries_before_cleanup(
    shared,  # noqa: F811
    portable,
    monkeypatch,
):
    store, artifacts = shared
    start, pods, manager = portable
    original = artifacts.publish_checkpoint

    def lose_ack(eid, data):
        original(eid, data)
        raise StorageUnavailable("lost acknowledgement")

    with start() as service, monkeypatch.context() as patch:
        patch.setattr(artifacts, "publish_checkpoint", lose_ack)
        handle = service.submit(make_request(manager))
        with pytest.raises(ExecutionOutcomeUnknownError):
            service.wait(handle)
        row = store.get(handle.execution_id)
        assert row.state == "finalizing" and row.cleanup_pending
        assert not pods.deleted_calls
    with start() as recovered:
        assert recovered.wait(handle).blocked_marker
        assert not store.get(handle.execution_id).cleanup_pending
        assert pods.invocations == 1
        assert not pods.list("Job")


def test_mismatched_service_namespace_rejected(shared, portable, monkeypatch):  # noqa: F811
    _, artifacts = shared
    start, pods, _ = portable
    monkeypatch.setattr(artifacts, "service_id", "different-service")
    with pytest.raises(ValueError, match="namespace"):
        start()
    assert not pods.invocations
