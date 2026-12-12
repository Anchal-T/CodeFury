"""Kubernetes security invariants: sandbox runtime, RBAC, isolation (ANC-24)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from kubernetes_test_support import FakeClient
from orchestrator.config_models import KubernetesRuntimeConfig
from orchestrator.execution.kubernetes_client import KubernetesError
from orchestrator.execution.kubernetes_manifests import build_job_manifest
from orchestrator.execution.kubernetes_runtime import KubernetesRuntime

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEPLOY = PROJECT_ROOT / "deploy" / "kubernetes"


def _job_manifest(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "name": "cf-test",
        "namespace": "codefury-workers",
        "image": "codefury-worker:dev",
        "pull_policy": "IfNotPresent",
        "labels": {"io.codefury.managed": "true"},
        "annotations": {},
        "active_deadline_s": 600,
        "termination_grace_s": 30,
        "cpu_request": "250m",
        "cpu_limit": "1",
        "memory_request": "256Mi",
        "memory_limit": "1Gi",
        "ephemeral_storage": "1Gi",
        "workspace_size": "1Gi",
    }
    kwargs.update(overrides)
    return build_job_manifest(**kwargs)


def _pod_spec(manifest: dict[str, Any]) -> dict[str, Any]:
    return manifest["spec"]["template"]["spec"]


def test_runtime_class_omitted_by_default() -> None:
    assert "runtimeClassName" not in _pod_spec(_job_manifest())


def test_runtime_class_applied_when_configured() -> None:
    spec = _pod_spec(_job_manifest(runtime_class_name="gvisor"))
    assert spec["runtimeClassName"] == "gvisor"


def test_worker_pod_baseline_isolation() -> None:
    spec = _pod_spec(_job_manifest())
    assert spec["automountServiceAccountToken"] is False
    assert spec["serviceAccountName"] == "codefury-worker"
    volume_kinds = {v["name"]: set(v) for v in spec["volumes"]}
    assert all("emptyDir" in kinds for kinds in volume_kinds.values())
    container = spec["containers"][0]
    context = container["securityContext"]
    assert context["allowPrivilegeEscalation"] is False
    assert context["capabilities"] == {"drop": ["ALL"]}
    assert context["readOnlyRootFilesystem"] is True
    assert context["runAsNonRoot"] is True
    assert spec["securityContext"]["runAsNonRoot"] is True
    assert spec["securityContext"]["seccompProfile"] == {"type": "RuntimeDefault"}


def _runtime_with_required_class(client: FakeClient) -> KubernetesRuntime:
    return KubernetesRuntime(
        kubernetes_config=KubernetesRuntimeConfig(
            context="kind-codefury",
            namespace="codefury-workers",
            runtime_class="gvisor",
            require_runtime_class=True,
        ),
        client=client,
    )


def test_required_runtime_class_fails_explicitly_when_missing() -> None:
    runtime = _runtime_with_required_class(FakeClient())
    with pytest.raises(KubernetesError, match="required RuntimeClass 'gvisor'"):
        runtime._ensure_required_runtime_class()


def test_required_runtime_class_passes_when_present() -> None:
    client = FakeClient()
    client.objects[("Runtimeclass", "gvisor")] = {
        "apiVersion": "node.k8s.io/v1",
        "kind": "RuntimeClass",
        "metadata": {"name": "gvisor"},
        "handler": "runsc",
    }
    runtime = _runtime_with_required_class(client)
    runtime._ensure_required_runtime_class()
    runtime._ensure_required_runtime_class()  # cached after first success


def test_unrequired_runtime_class_is_not_preflighted() -> None:
    runtime = KubernetesRuntime(
        kubernetes_config=KubernetesRuntimeConfig(
            context="kind-codefury",
            namespace="codefury-workers",
            runtime_class="gvisor",
            require_runtime_class=False,
        ),
        client=FakeClient(),
    )
    runtime._ensure_required_runtime_class()  # must not raise


def _load_yaml(name: str) -> list[dict[str, Any]]:
    with (DEPLOY / name).open(encoding="utf-8") as stream:
        return [doc for doc in yaml.safe_load_all(stream) if doc]


def test_rbac_keeps_worker_identity_permissionless() -> None:
    docs = _load_yaml("rbac.yaml")
    service_accounts = {
        doc["metadata"]["name"]: doc for doc in docs if doc["kind"] == "ServiceAccount"
    }
    assert (
        service_accounts["codefury-worker"]["automountServiceAccountToken"]
        is False
    )
    bindings = [doc for doc in docs if doc["kind"] == "RoleBinding"]
    for binding in bindings:
        for subject in binding.get("subjects", []):
            assert subject.get("name") != "codefury-worker", binding

    roles = [doc for doc in docs if doc["kind"] == "Role"]
    assert roles, "controller Role expected"
    for role in roles:
        for rule in role.get("rules", []):
            assert "*" not in rule.get("verbs", [])
            if "secrets" in rule.get("resources", []):
                assert rule.get("resourceNames") == ["codefury-cache-token"]
    # The only ClusterRole is the RuntimeClass preflight reader: RuntimeClass
    # is cluster-scoped, so the namespaced Role cannot grant it. Read-only,
    # bound solely to the controller ServiceAccount.
    cluster_roles = [doc for doc in docs if doc["kind"] == "ClusterRole"]
    assert len(cluster_roles) == 1
    cluster_rules = cluster_roles[0].get("rules", [])
    assert len(cluster_rules) == 1
    assert cluster_rules[0]["apiGroups"] == ["node.k8s.io"]
    assert cluster_rules[0]["resources"] == ["runtimeclasses"]
    assert set(cluster_rules[0]["verbs"]) <= {"get", "list", "watch"}
    cluster_bindings = [
        doc for doc in docs if doc["kind"] == "ClusterRoleBinding"
    ]
    assert len(cluster_bindings) == 1
    subjects = cluster_bindings[0].get("subjects", [])
    assert subjects == [
        {
            "kind": "ServiceAccount",
            "name": "codefury-controller",
            "namespace": "codefury-workers",
        }
    ]


def test_networkpolicies_deny_by_default_with_narrow_exceptions() -> None:
    docs = _load_yaml("networkpolicy.yaml")
    policies = [doc for doc in docs if doc["kind"] == "NetworkPolicy"]
    default_deny = [
        policy
        for policy in policies
        if policy["spec"].get("podSelector") == {}
        and set(policy["spec"].get("policyTypes", [])) == {"Ingress", "Egress"}
        and "ingress" not in policy["spec"]
        and "egress" not in policy["spec"]
    ]
    assert default_deny, "default-deny policy expected"

    cache_ingress = [
        policy
        for policy in policies
        if policy["metadata"]["name"] == "codefury-git-cache-ingress"
    ]
    assert cache_ingress
    rules = cache_ingress[0]["spec"]["ingress"]
    assert rules[0]["from"][0]["podSelector"]["matchLabels"] == {
        "io.codefury.runtime": "kubernetes"
    }
    assert rules[0]["ports"] == [{"protocol": "TCP", "port": 8080}]

    # No artifact-storage egress exception exists for any Pod selector:
    # object storage is the controller's path, never the worker Pods'.
    policy_names = {policy["metadata"]["name"] for policy in policies}
    assert "codefury-controller-egress-artifacts" not in policy_names


def test_gvisor_runtimeclass_manifest() -> None:
    docs = _load_yaml("runtimeclass-gvisor.yaml")
    classes = [doc for doc in docs if doc["kind"] == "RuntimeClass"]
    assert len(classes) == 1
    assert classes[0]["metadata"]["name"] == "gvisor"
    assert classes[0]["handler"] == "runsc"
