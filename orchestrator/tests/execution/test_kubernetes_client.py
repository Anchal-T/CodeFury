"""Unit tests for the kubectl subprocess client (fake ``_execute`` seam)."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from orchestrator.execution import kubernetes_client
from orchestrator.execution.kubernetes_client import (
    KubectlClient,
    KubernetesError,
    KubernetesTimeoutError,
    OwnershipConflictError,
)

Handler = Callable[[Sequence[str], "bytes | None"], subprocess.CompletedProcess[bytes]]


def _completed(
    args: Sequence[str],
    returncode: int = 0,
    stdout: bytes = b"",
    stderr: bytes = b"",
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.CompletedProcess(list(args), returncode, stdout, stderr)


class FakeKubectlClient(KubectlClient):
    """KubectlClient whose subprocess seam records calls and replies canned."""

    def __init__(self, handler: Handler | None = None, **kwargs: object) -> None:
        super().__init__(context="test-context", namespace="test-ns", **kwargs)  # type: ignore[arg-type]
        self.handler = handler
        self.calls: list[tuple[list[str], bytes | None, float | None]] = []

    def _execute(
        self,
        args: Sequence[str],
        *,
        input_bytes: bytes | None,
        timeout_s: float | None,
    ) -> subprocess.CompletedProcess[bytes]:
        argv = list(args)
        self.calls.append((argv, input_bytes, timeout_s))
        if self.handler is not None:
            return self.handler(argv, input_bytes)
        return _completed(argv)

    def argv_calls(self) -> list[list[str]]:
        return [call[0] for call in self.calls]


def _json_bytes(payload: object) -> bytes:
    return json.dumps(payload).encode("utf-8")


@pytest.mark.parametrize(
    "overrides",
    [
        {"context": ""},
        {"context": "   "},
        {"namespace": ""},
        {"namespace": " "},
        {"kubectl_bin": ""},
        {"timeout_s": 0},
        {"timeout_s": -1.0},
    ],
)
def test_constructor_rejects_invalid_arguments(overrides: dict) -> None:
    kwargs: dict = {"context": "ctx", "namespace": "ns"}
    kwargs.update(overrides)
    with pytest.raises(ValueError):
        KubectlClient(**kwargs)


def test_constructor_strips_and_stores_values() -> None:
    client = KubectlClient(context=" ctx ", namespace=" ns ", timeout_s=3.5)
    assert (client.context, client.namespace, client.timeout_s) == ("ctx", "ns", 3.5)


def test_get_not_found_returns_none() -> None:
    def handler(args: Sequence[str], _input: bytes | None) -> subprocess.CompletedProcess[bytes]:
        return _completed(args, 1, stderr=b'Error from server (NotFound): jobs "x" not found')

    client = FakeKubectlClient(handler)
    assert client.get("Job", "x") is None
    assert client.argv_calls() == [["get", "Job", "x", "-o", "json"]]


def test_get_success_parses_json_object() -> None:
    payload = {"apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": "x", "uid": "u1"}}

    def handler(args: Sequence[str], _input: bytes | None) -> subprocess.CompletedProcess[bytes]:
        return _completed(args, stdout=_json_bytes(payload))

    client = FakeKubectlClient(handler)
    assert client.get("Job", "x") == payload


def test_get_non_not_found_error_raises() -> None:
    def handler(args: Sequence[str], _input: bytes | None) -> subprocess.CompletedProcess[bytes]:
        return _completed(args, 1, stderr=b"Error from server (Forbidden): denied")

    with pytest.raises(KubernetesError, match="Forbidden"):
        FakeKubectlClient(handler).get("Job", "x")


def test_list_returns_items_and_sends_selector() -> None:
    items = [{"metadata": {"name": "a"}}, {"metadata": {"name": "b"}}]

    def handler(args: Sequence[str], _input: bytes | None) -> subprocess.CompletedProcess[bytes]:
        return _completed(args, stdout=_json_bytes({"kind": "JobList", "items": items}))

    client = FakeKubectlClient(handler)
    assert client.list("Job", selector="app=cf") == items
    assert client.argv_calls() == [["get", "Job", "-o", "json", "-l", "app=cf"]]


def test_list_without_items_key_returns_empty_list() -> None:
    def handler(args: Sequence[str], _input: bytes | None) -> subprocess.CompletedProcess[bytes]:
        return _completed(args, stdout=_json_bytes({"kind": "JobList"}))

    assert FakeKubectlClient(handler).list("Job") == []


def _delete_handler(uid: str) -> Handler:
    def handler(args: Sequence[str], _input: bytes | None) -> subprocess.CompletedProcess[bytes]:
        if args[0] == "get":
            payload = {"metadata": {"name": "job-1", "uid": uid}}
            return _completed(args, stdout=_json_bytes(payload))
        return _completed(args, stdout=b'job.batch "job-1" deleted')

    return handler


def test_delete_uid_match_deletes_and_returns_true() -> None:
    client = FakeKubectlClient(_delete_handler("uid-1"))
    assert client.delete("Job", "job-1", uid="uid-1") is True
    assert client.argv_calls()[0] == ["get", "Job", "job-1", "-o", "json"]
    assert client.argv_calls()[1][:3] == ["delete", "Job", "job-1"]


def test_delete_uid_mismatch_raises_without_delete_argv() -> None:
    client = FakeKubectlClient(_delete_handler("other-uid"))
    with pytest.raises(OwnershipConflictError):
        client.delete("Job", "job-1", uid="uid-1")
    assert all(argv[0] != "delete" for argv in client.argv_calls())


def test_delete_absent_with_uid_returns_false_without_delete_argv() -> None:
    def handler(args: Sequence[str], _input: bytes | None) -> subprocess.CompletedProcess[bytes]:
        return _completed(args, 1, stderr=b'jobs "gone" not found')

    client = FakeKubectlClient(handler)
    assert client.delete("Job", "gone", uid="uid-1") is False
    assert all(argv[0] != "delete" for argv in client.argv_calls())


def test_delete_without_uid_uses_ignore_not_found() -> None:
    def handler(args: Sequence[str], _input: bytes | None) -> subprocess.CompletedProcess[bytes]:
        return _completed(args, stdout=b'job.batch "job-1" deleted')

    client = FakeKubectlClient(handler)
    assert client.delete("Job", "job-1") is True
    assert client.argv_calls() == [["delete", "Job", "job-1", "--ignore-not-found"]]


def test_exec_adds_stdin_flag_only_when_input_given() -> None:
    client = FakeKubectlClient()
    client.exec("pod-0", ["sh", "-c", "true"])
    client.exec("pod-0", ["cat"], input_bytes=b"payload")
    first, second = client.argv_calls()
    assert first == ["exec", "pod-0", "--", "sh", "-c", "true"]
    assert "-i" not in first
    assert second == ["exec", "pod-0", "-i", "--", "cat"]
    assert client.calls[1][1] == b"payload"


def test_exec_nonzero_exit_returned_not_raised() -> None:
    def handler(args: Sequence[str], _input: bytes | None) -> subprocess.CompletedProcess[bytes]:
        return _completed(args, 3, stderr=b"boom")

    client = FakeKubectlClient(handler)
    result = client.exec("pod-0", ["false"])
    assert result.returncode == 3
    assert client.argv_calls() == [["exec", "pod-0", "--", "false"]]


def test_exec_rejects_empty_pod_or_argv() -> None:
    client = FakeKubectlClient()
    with pytest.raises(ValueError, match="pod"):
        client.exec(" ", ["true"])
    with pytest.raises(ValueError, match="argv"):
        client.exec("pod-0", [])


def test_apply_sends_parseable_json_manifest_on_stdin() -> None:
    manifest = {"apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": "j"}}
    client = FakeKubectlClient()
    client.apply(manifest)
    argv, payload, _timeout = client.calls[0]
    assert argv == ["apply", "-f", "-", "-o", "json"]
    assert payload is not None
    assert json.loads(payload.decode("utf-8")) == manifest


def test_cp_from_pod_argv_shape() -> None:
    client = FakeKubectlClient()
    local = Path("downloads") / "result.txt"
    client.cp_from_pod("pod-0", "/workspace/out/result.txt", local)
    client.cp_from_pod("pod-0", "/workspace/out/result.txt", local)
    first, _second = client.argv_calls()
    assert first == ["cp", "pod-0:/workspace/out/result.txt", str(local)]


def test_cp_to_pod_argv_shape() -> None:
    client = FakeKubectlClient()
    local = Path("uploads") / "input.txt"
    client.cp_to_pod("pod-0", local, "/workspace/in/input.txt")
    client.cp_to_pod("pod-0", local, "/workspace/in/input.txt")
    first, _second = client.argv_calls()
    assert first == ["cp", str(local), "pod-0:/workspace/in/input.txt"]


def test_run_nonzero_exit_raises_with_stderr_tail() -> None:
    def handler(args: Sequence[str], _input: bytes | None) -> subprocess.CompletedProcess[bytes]:
        return _completed(args, 2, stderr=b"some detailed kubectl failure")

    with pytest.raises(KubernetesError, match="some detailed kubectl failure"):
        FakeKubectlClient(handler).run(["get", "Job", "x"])


def test_timeout_expired_surfaces_as_kubernetes_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        raise subprocess.TimeoutExpired(cmd=command, timeout=10.0)

    monkeypatch.setattr(kubernetes_client.subprocess, "run", fake_run)
    client = KubectlClient(context="ctx", namespace="ns")
    with pytest.raises(KubernetesTimeoutError):
        client.run(["get", "Job", "x"])


def test_missing_kubectl_binary_surfaces_as_kubernetes_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        raise OSError("No such file or directory")

    monkeypatch.setattr(kubernetes_client.subprocess, "run", fake_run)
    client = KubectlClient(context="ctx", namespace="ns")
    with pytest.raises(KubernetesError, match="failed to run kubectl binary"):
        client.run(["get", "Job", "x"])


def test_exec_streams_bundle_from_file(tmp_path, monkeypatch) -> None:
    bundle = tmp_path / "upload.bundle"
    bundle.write_bytes(b"binary\x00data")

    def run(command, *, stdin, input, **kwargs):
        assert command[-5:] == ["exec", "pod-0", "-i", "--", "publish"]
        assert input is None and stdin.read() == bundle.read_bytes()
        return _completed(command)

    monkeypatch.setattr(kubernetes_client.subprocess, "run", run)
    KubectlClient(context="ctx", namespace="ns").exec("pod-0", ["publish"], input_file=bundle)
