"""Staged artifact unit tests without a cluster, network or S3 SDK."""

import hashlib
import json
from io import BytesIO
from types import SimpleNamespace

import pytest
from local_executor_support import FakeRunner, _git, make_request

from orchestrator.execution.artifacts import ArtifactError
from orchestrator.execution.execution_store import ExecutionStore
from orchestrator.execution.execution_store_models import canonical_request
from orchestrator.execution.local_executor import LocalExecutor
from orchestrator.execution.process_runtime import ProcessRuntime
from orchestrator.execution.s3_artifacts import S3Artifacts
from orchestrator.execution.staged_result import decode_staged
from orchestrator.execution.worktree_manager import WorktreeManager


def encoded(request, bundle=b"", **changes):
    command = dict(returncode=0, stdout="", stderr="", timed_out=False, duration_s=0.1)
    data = dict(execution_id="run", request_hash=canonical_request(request)[1],
                worker=command, tests=dict(command, passed=True, output=""),
                transfer_sha=None, blocked_marker=False)
    data.update(changes)
    body = json.dumps(data).encode() + b"\n" + bundle
    return hashlib.sha256(body).digest() + body


def test_decode_checks_identity_and_bundle_before_writing(tmp_path):
    request = make_request(WorktreeManager(tmp_path, tmp_path / "ws"), base_sha="a" * 40)
    for data in (None, b"invalid", encoded(request, execution_id="other"),
                 encoded(request, request_hash="bad"), encoded(request, b"unclaimed"),
                 encoded(request, transfer_sha="b" * 40)):
        with pytest.raises(ArtifactError):
            decode_staged(data, "run", request, tmp_path)
        assert not (tmp_path / "result.bundle").exists()
    valid = encoded(request, b"bundle", transfer_sha="b" * 40)
    result = decode_staged(valid, "run", request, tmp_path)
    assert result.tests.passed and result.bundle_path.read_bytes() == b"bundle"


class MemoryClient:
    meta = SimpleNamespace(endpoint_url="https://example.invalid")

    def __init__(self):
        self.objects = {}

    def put_object(self, *, Bucket, Key, Body, IfNoneMatch):
        assert IfNoneMatch == "*" and Key not in self.objects
        self.objects[Key] = Body

    def get_object(self, *, Bucket, Key):
        data = self.objects[Key]
        return dict(Body=BytesIO(data), ContentLength=len(data))


class Adapter(ProcessRuntime):
    def configure_artifacts(self, artifacts):
        self.artifacts = artifacts

    def run(self, session, request, *, runner):
        return decode_staged(encoded(request), "run", request, session)

    def release_staging(self, session):
        self.released = True

    def cleanup_published(self, record, service_id):
        self.cleaned = self.released and self.artifacts.published(record.execution_id)


def test_adapter_can_publish_unchanged_uppercase_base(tmp_path, git_init):
    repo = tmp_path / "repo"
    git_init(repo)
    _git(["commit", "--allow-empty", "-m", "base"], repo)
    trees = WorktreeManager(repo, tmp_path / "ws")
    request = make_request(trees, base_sha=trees.head_sha().upper())
    runtime = Adapter()
    with ExecutionStore(tmp_path / "journal.db") as store:
        artifacts = S3Artifacts(MemoryClient(), "bucket", store.service_id)
        with LocalExecutor(worktrees=trees, runner=FakeRunner(), runtime=runtime,
                           execution_store=store, shared_artifacts=artifacts) as executor:
            result = executor.wait(executor.submit(request))
            assert result.state == "succeeded", result.error
            assert runtime.cleaned and artifacts.read(result.execution_id) == (result, None)
            assert not trees.staged_commit_present(request.task_id, request.base_sha, "0" * 40)


def test_checkpoint_publication_verifies_readback_without_a_server(tmp_path):
    from unittest.mock import Mock

    from orchestrator.execution.code_checkpoints import CodeCheckpoints

    trees = WorktreeManager(tmp_path, tmp_path / "ws")
    request = make_request(trees, base_sha="a" * 40, prompt="private prompt")
    result = SimpleNamespace(execution_id="run", blocked_marker=True, commit_sha="b" * 40,
                             changed_files=("out",), tests_passed=True)
    storage = Mock()
    storage.checkpoint.return_value = b"stale"
    checkpoints = CodeCheckpoints(SimpleNamespace(service_id="controller"), storage, trees)
    with pytest.raises(ArtifactError, match="read-back"):
        checkpoints.publish(request, result, b"bundle")
    key, metadata = storage.publish_checkpoint.call_args.args
    assert key == "run" and request.prompt.encode() not in metadata
    assert json.loads(metadata)["bundle_sha256"] == hashlib.sha256(b"bundle").hexdigest()
    storage.checkpoint.return_value = metadata
    checkpoints.publish(request, result, b"bundle")
