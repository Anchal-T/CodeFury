"""Opt-in kind/API server check; no Pods are scheduled or images pulled."""

from __future__ import annotations

import json
import os
from uuid import uuid4

import pytest
from orchestrator.execution.kubernetes_client import (
    KubectlClient,
    KubernetesError,
    OwnershipConflictError,
)
from orchestrator.execution.kubernetes_observation import RESOURCE, ExecutionBinding
from orchestrator.execution.kubernetes_observer import ExecutionObserver

pytestmark = [
    pytest.mark.kubernetes,
    pytest.mark.skipif(
        os.getenv("CODEFURY_K8S_OBSERVER_E2E") != "1",
        reason="requires disposable kind-codefury with observer.yaml installed",
    ),
]


class _Registrar(KubectlClient):
    def run(self, args, **kwargs):
        account = "system:serviceaccount:codefury-workers:codefury-controller"
        return super().run([f"--as={account}", *args], **kwargs)


class _ObserverAccount(KubectlClient):
    def run(self, args, **kwargs):
        account = "system:serviceaccount:codefury-workers:codefury-observer"
        return super().run([f"--as={account}", *args], **kwargs)


def test_status_subresource_relist_and_uid_precondition(monkeypatch):
    monkeypatch.setenv("CODEFURY_K8S_OBSERVER", "1")
    config = {"context": "kind-codefury", "namespace": "codefury-workers"}
    client = KubectlClient(**config)
    limited = _ObserverAccount(**config)
    assert not client.list(RESOURCE), "use a fresh disposable namespace"
    eid = uuid4().hex
    name = ExecutionBinding("test", eid, "").name
    manifest = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": name,
            "labels": {
                "io.codefury.managed": "true",
                "io.codefury.runtime": "kubernetes",
                "io.codefury.service_id": "test",
                "io.codefury.execution_id": eid,
            },
        },
        "spec": {
            "suspend": True,
            "template": {
                "spec": {
                    "restartPolicy": "Never",
                    "containers": [{"name": "fixture", "image": "example.invalid/test:unpulled"}],
                }
            },
        },
    }

    def create_job(job_name):
        manifest["metadata"]["name"] = job_name
        result = client.run(
            ["create", "-f", "-", "-o", "json"], input_bytes=json.dumps(manifest).encode()
        )
        return json.loads(result.stdout)["metadata"]["uid"]

    uid = create_job(name)
    try:
        binding = ExecutionBinding("test", eid, uid)
        binding.register(_Registrar(**config))
        observer = ExecutionObserver(limited)
        assert observer.reconcile() == 1
        for verb, resource in [
            ("create", "jobs"),
            ("delete", "jobs"),
            ("get", "secrets"),
            ("create", RESOURCE),
            ("patch", RESOURCE),
        ]:
            with pytest.raises(KubernetesError):
                limited.run(["auth", "can-i", verb, resource])
        first = client.get(RESOURCE, name)
        assert first["status"] == {
            "jobPhase": "Pending",
            "podPhase": "Missing",
            "observedGeneration": 1,
            "conflict": "",
        }
        assert observer.reconcile() == 0
        assert (
            client.get(RESOURCE, name)["metadata"]["resourceVersion"]
            == first["metadata"]["resourceVersion"]
        )
        with pytest.raises(KubernetesError, match="cannot be changed"):
            client.run(
                ["patch", RESOURCE, name, "--type=merge", "-p", '{"spec":{"jobUID":"stale"}}']
            )
        with pytest.raises(OwnershipConflictError):
            client.delete("Job", name, uid="stale")
        assert client.get("Job", name)["metadata"]["uid"] == uid

        # Force the Pod watch to expire. A new process must relist the Job-only event.
        ExecutionObserver(KubectlClient(**config, timeout_s=1)).watch_once()
        other_uid = create_job(name + "-copy")
        try:
            assert ExecutionObserver(limited).reconcile() == 1
            assert client.get(RESOURCE, name)["status"]["conflict"] == "DuplicateJob"
            assert binding.stop_hint(client)
            assert ExecutionObserver(limited).reconcile() == 0
        finally:
            client.delete("Job", name + "-copy", uid=other_uid)
        assert observer.reconcile() == 1
        assert client.get(RESOURCE, name)["status"] == first["status"]
    finally:
        client.delete("Job", name, uid=uid)
        # API-server-only fixtures lack a GC controller.
        client.run(["delete", RESOURCE, name, "--ignore-not-found"])
