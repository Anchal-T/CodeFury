"""Kubernetes runtime configuration loading and validation tests (ANC-11)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from orchestrator.config import load_config
from orchestrator.config_models import parse_cpu_millicores, parse_memory_bytes


def _write(tmp_path: Path, execution: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"execution": execution}), encoding="utf-8")
    return path


def _kubernetes(**overrides: object) -> dict:
    section: dict = {
        "context": "kind-codefury",
        "namespace": "codefury-workers",
        "image": "codefury-worker:anc11",
        "storage_class": "standard",
        "workspace_size": "1Gi",
        "cpu_request": "250m",
        "cpu_limit": "1",
        "memory_request": "256Mi",
        "memory_limit": "1Gi",
        "poll_interval_s": 1,
        "api_timeout_s": 10,
    }
    section.update(overrides)
    return section


def test_loads_valid_kubernetes_section(tmp_path: Path) -> None:
    path = _write(tmp_path, {"runtime": "kubernetes", "kubernetes": _kubernetes()})
    config = load_config(path)
    assert config.execution.runtime == "kubernetes"
    k8s = config.execution.kubernetes
    assert (k8s.context, k8s.namespace, k8s.storage_class) == (
        "kind-codefury",
        "codefury-workers",
        "standard",
    )
    assert k8s.cpu_limit == "1" and k8s.memory_limit == "1Gi"


@pytest.mark.parametrize("missing", ["context", "namespace"])
def test_kubernetes_runtime_requires_explicit_targeting(tmp_path: Path, missing: str) -> None:
    section = _kubernetes()
    del section[missing]
    path = _write(tmp_path, {"runtime": "kubernetes", "kubernetes": section})
    with pytest.raises(ValueError, match=missing):
        load_config(path)


@pytest.mark.parametrize(
    "key,value",
    [("cpu_limit", "banana"), ("memory_request", "lots"), ("workspace_size", "-3Gi")],
)
def test_invalid_quantities_rejected(tmp_path: Path, key: str, value: str) -> None:
    path = _write(
        tmp_path,
        {"runtime": "kubernetes", "kubernetes": _kubernetes(**{key: value})},
    )
    with pytest.raises(ValueError, match="quantity"):
        load_config(path)


def test_request_above_limit_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        {
            "runtime": "kubernetes",
            "kubernetes": _kubernetes(cpu_request="4", cpu_limit="1"),
        },
    )
    with pytest.raises(ValueError, match="cpu_request"):
        load_config(path)
    path = _write(
        tmp_path,
        {
            "runtime": "kubernetes",
            "kubernetes": _kubernetes(
                memory_request="2Gi", memory_limit="1Gi"
            ),
        },
    )
    with pytest.raises(ValueError, match="memory_request"):
        load_config(path)


def test_kubernetes_without_storage_class_loads(tmp_path: Path) -> None:
    section = _kubernetes()
    del section["storage_class"]
    path = _write(tmp_path, {"runtime": "kubernetes", "kubernetes": section})
    config = load_config(path)
    assert config.execution.runtime == "kubernetes"
    assert config.execution.kubernetes.storage_class is None


def test_process_default_unaffected_by_missing_kubernetes_section(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path, {"runtime": "process"})
    config = load_config(path)
    assert config.execution.runtime == "process"
    assert config.execution.kubernetes.context is None


def test_quantity_parsers() -> None:
    assert parse_cpu_millicores("250m") == 250
    assert parse_cpu_millicores("1") == 1000
    assert parse_cpu_millicores("0.5") == 500
    assert parse_memory_bytes("256Mi") == 256 * 1024**2
    assert parse_memory_bytes("1Gi") == 1024**3
    assert parse_memory_bytes("1024") == 1024
    with pytest.raises(ValueError):
        parse_cpu_millicores("fast")
    with pytest.raises(ValueError):
        parse_memory_bytes("12Parsecs")


def _deploy_docs(name: str) -> list[dict]:
    deploy_dir = Path(__file__).resolve().parents[3] / "deploy" / "kubernetes"
    return [doc for doc in yaml.safe_load_all((deploy_dir / name).read_text()) if doc]


def test_cache_deployment_matches_runtime_config_defaults() -> None:
    """Pin the constants shared by config defaults and the cache manifests.

    The DaemonSet, NetworkPolicies, and RBAC cannot read Python config, so
    this contract test is what fails when one side changes without the other.
    """
    from orchestrator.config_models import KubernetesRuntimeConfig
    from orchestrator.execution.kubernetes_cache import CACHE_SERVER_SCRIPT

    defaults = KubernetesRuntimeConfig()
    (daemonset,) = [
        doc for doc in _deploy_docs("git-cache-daemonset.yaml")
        if doc["kind"] == "DaemonSet"
    ]
    pod_spec = daemonset["spec"]["template"]["spec"]
    (container,) = pod_spec["containers"]
    assert container["command"][1] == CACHE_SERVER_SCRIPT
    assert container["ports"][0]["containerPort"] == defaults.cache_port
    assert (
        container["readinessProbe"]["httpGet"]["port"] == defaults.cache_port
    )
    env = {entry["name"]: entry for entry in container["env"]}
    secret_ref = env["CODEFURY_CACHE_TOKEN"]["valueFrom"]["secretKeyRef"]
    assert secret_ref["name"] == defaults.cache_secret_name
    (cache_volume,) = [
        volume for volume in pod_spec["volumes"] if "emptyDir" in volume
    ]
    app_limit = int(env["CODEFURY_CACHE_MAX_BYTES"]["value"])
    assert app_limit <= parse_memory_bytes(cache_volume["emptyDir"]["sizeLimit"])

    roles = [
        doc for doc in _deploy_docs("rbac.yaml") if doc["kind"] == "Role"
    ]
    resource_names = [
        name
        for role in roles
        for rule in role["rules"]
        for name in rule.get("resourceNames", [])
    ]
    assert defaults.cache_secret_name in resource_names

    policy_ports = {
        port["port"]
        for policy in _deploy_docs("networkpolicy.yaml")
        for direction in ("egress", "ingress")
        for rule in policy["spec"].get(direction, [])
        for port in rule.get("ports", [])
    }
    assert defaults.cache_port in policy_ports
