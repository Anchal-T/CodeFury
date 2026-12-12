"""ANC-18: only live identity checks can authorize cleanup, never CR status."""

import copy
import json
from types import SimpleNamespace

import pytest
from kubernetes_test_support import FakeClient
from orchestrator.execution.kubernetes_client import KubernetesError
from orchestrator.execution.kubernetes_job import KubernetesJobManager
from orchestrator.execution.kubernetes_observation import RESOURCE, ExecutionBinding
from orchestrator.execution.kubernetes_observer import ExecutionObserver
from orchestrator.execution.kubernetes_recovery import KubernetesRecovery

BINDING = ExecutionBinding("svc", "execution", "job-uid")
NAME = BINDING.name


class _API(FakeClient):
    """Only the Worker Service can register; the observer can only CAS status."""

    def __init__(self):
        super().__init__()
        self.patches = 0
        self.race = False

    @property
    def cr(self):
        return self.objects[(RESOURCE.capitalize(), NAME)]

    def run(self, args, *, input_bytes=None, **kwargs):
        if args == ["create", "-f", "-"]:
            item = json.loads(input_bytes)
            item["metadata"].update(uid="cr-1", generation=1, resourceVersion="1")
            assert item["metadata"]["ownerReferences"][0]["uid"] == "job-uid"
            self.objects[(RESOURCE.capitalize(), NAME)] = item
            return
        assert args[:5] == ["patch", RESOURCE, NAME, "--subresource=status", "--type=json"]
        patch = json.loads(args[args.index("-p") + 1])
        if self.race:
            self.race = False
            self.cr["metadata"]["resourceVersion"] = "23"
        for op, key in zip(patch[:2], ("uid", "resourceVersion")):
            assert op["op"] == "test" and op["path"] == f"/metadata/{key}"
            if op["value"] != self.cr["metadata"][key]:
                raise KubernetesError("concurrent update")
        assert patch[2]["path"] == "/status"
        self.cr["status"] = patch[2]["value"]
        self.patches += 1


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv("CODEFURY_K8S_OBSERVER", "1")
    client = _API()
    client.apply(
        {
            "kind": "Job",
            "metadata": {
                "name": NAME,
                "uid": "job-uid",
                "labels": {
                    "io.codefury.managed": "true",
                    "io.codefury.runtime": "kubernetes",
                    "io.codefury.service_id": "svc",
                    "io.codefury.execution_id": "execution",
                },
                "annotations": {"secret": "not-in-status"},
            },
            "status": {"active": 1},
        }
    )
    BINDING.register(client)
    return client


def _recover(client):
    recovery = KubernetesRecovery(KubernetesJobManager(client), client)
    record = SimpleNamespace(
        execution_id="execution",
        runtime_kind="kubernetes",
        state="running",
        container_name=NAME,
        container_id="job-uid",
    )
    return recovery.reconcile([record], service_id="svc")


def test_restart_relist_conflict_and_repeated_events_are_idempotent(api):
    observer = ExecutionObserver(api)
    api.race = True
    with pytest.raises(KubernetesError, match="relist"):
        observer.reconcile()
    assert "status" not in api.cr
    assert ExecutionObserver(api).reconcile() == 1
    assert api.cr["status"] == {
        "observedGeneration": 1,
        "jobPhase": "Active",
        "podPhase": "Running",
        "conflict": "",
    }
    assert observer.reconcile() == ExecutionObserver(api).reconcile() == 0
    assert "not-in-status" not in json.dumps(api.cr)
    del api.objects[("Pod", NAME + "-worker")]
    assert observer.reconcile() == 1
    assert api.cr["status"]["podPhase"] == "Missing"
    assert api.patches == 2 and not api.deleted_calls and len(api.applied) == 1


@pytest.mark.parametrize("fault", ["JobIdentity", "DuplicateJob", "PodIdentity", "DuplicatePod"])
def test_observer_and_restart_fence_the_same_conflicts(api, fault):
    job = api.objects[("Job", NAME)]
    pod = api.objects[("Pod", NAME + "-worker")]
    if fault == "JobIdentity":
        job["metadata"]["uid"] = "replacement-job"
    elif fault == "DuplicateJob":
        duplicate = copy.deepcopy(job)
        duplicate["metadata"].update(name="other", uid="other-uid")
        api.apply(duplicate)
    elif fault == "PodIdentity":
        pod["metadata"]["ownerReferences"][0]["uid"] = "old-job"
    else:
        duplicate = copy.deepcopy(pod)
        duplicate["metadata"].update(name="second", uid="second-uid")
        api.apply(duplicate)
    assert ExecutionObserver(api).reconcile() == 1
    assert api.cr["status"]["conflict"] == fault
    api.cr["status"]["conflict"] = ""  # stale optimistic observer cannot authorize deletion
    result = _recover(api)
    assert fault in result.cleanup_errors["execution"]
    assert not result.cleaned_execution_ids
    assert not api.deleted_calls


def test_stale_cr_and_controller_outage_never_authorize_actions(api, monkeypatch):
    recovery = KubernetesRecovery(KubernetesJobManager(api), api)
    api.cr["status"] = {"observedGeneration": 1, "jobPhase": "Failed"}
    assert BINDING.stop_hint(api)
    assert recovery.wait_for_worker_pod(NAME, binding=BINDING) == NAME + "-worker"
    api.cr["spec"]["jobUID"] = "other"
    assert not BINDING.stop_hint(api)
    api.cr["spec"]["jobUID"] = BINDING.job_uid
    api.cr["status"]["observedGeneration"] = 2
    assert not BINDING.stop_hint(api)

    def unavailable(*args, **kwargs):
        raise KubernetesError("offline")

    monkeypatch.setattr(api, "run", unavailable)
    monkeypatch.setattr(api, "get", unavailable)
    BINDING.register(api)
    assert recovery.wait_for_worker_pod(NAME, binding=BINDING) == NAME + "-worker"
    assert not api.deleted_calls


def test_verified_terminal_hint_shortens_wait_without_publishing_success(api):
    recovery = KubernetesRecovery(KubernetesJobManager(api), api)
    del api.objects[("Pod", NAME + "-worker")]
    job = api.objects[("Job", NAME)]
    job["status"] = {"conditions": [{"type": "Complete", "status": "True"}]}
    assert ExecutionObserver(api).reconcile() == 1
    with pytest.raises(KubernetesError, match="stopped before staging: Complete"):
        recovery.wait_for_worker_pod(NAME, binding=BINDING, timeout_s=1)
    assert not api.deleted_calls


def test_missing_job_stale_pod_is_not_deleted_even_if_labels_match(api):
    del api.objects[("Job", NAME)]
    pod = api.objects[("Pod", NAME + "-worker")]
    pod["metadata"]["ownerReferences"][0]["uid"] = "another-job"
    assert "PodIdentity" in _recover(api).cleanup_errors["execution"]
    assert not api.deleted_calls


def test_watch_disconnect_then_relist_does_not_replay_stale_pods(api, monkeypatch):
    observer = ExecutionObserver(api)
    calls = 0

    def watch():
        nonlocal calls
        calls += 1
        if calls == 1:
            del api.objects[("Pod", NAME + "-worker")]
            raise OSError("broken watch")
        raise KeyboardInterrupt

    monkeypatch.setattr(observer, "watch_once", watch)
    monkeypatch.setattr("orchestrator.execution.kubernetes_observer.time.sleep", lambda _: None)
    with pytest.raises(KeyboardInterrupt):
        observer.run()
    assert calls == api.patches == 2
    assert api.cr["status"]["podPhase"] == "Missing"


def test_disabled_worker_never_touches_cr(monkeypatch):
    monkeypatch.delenv("CODEFURY_K8S_OBSERVER", raising=False)
    client = _API()
    BINDING.register(client)
    assert not BINDING.stop_hint(client)
    assert not client.objects


def test_prepare_failure_without_verified_uid_keeps_same_label_job(api):
    pending = []
    recovery = KubernetesRecovery(KubernetesJobManager(api), api)
    recovery.cleanup_failed_prepare(None, NAME, lambda: pending.append(True))
    assert pending == [True]
    assert not api.deleted_calls


def test_live_session_never_deletes_a_replacement(api):
    recovery = KubernetesRecovery(KubernetesJobManager(api), api)
    session = SimpleNamespace(
        service_id=BINDING.service_id,
        execution_id=BINDING.execution_id,
        job_name=NAME,
        job_uid="stale",
    )
    with pytest.raises(KubernetesError, match="JobIdentity"):
        recovery.terminate_session(session)
    assert not api.deleted_calls


def test_namespace_change_never_claims_absence_or_deletes_local_job(api):
    recovery = KubernetesRecovery(KubernetesJobManager(api), api)
    record = SimpleNamespace(
        execution_id="execution", runtime_kind="kubernetes", state="running",
        container_name=f"other/{NAME}", container_id="job-uid",
    )
    result = recovery.reconcile([record], service_id="svc")
    assert "namespace" in result.cleanup_errors["execution"]
    assert not result.cleaned_execution_ids and not api.deleted_calls


def test_ambiguous_orphans_are_not_independently_swept(api):
    duplicate = copy.deepcopy(api.objects[("Job", NAME)])
    duplicate["metadata"].update(name="other", uid="other-uid")
    api.apply(duplicate)
    recovery = KubernetesRecovery(KubernetesJobManager(api), api)
    result = recovery.reconcile([], service_id="svc")
    assert "execution" in result.cleanup_errors and not api.deleted_calls
