"""Real-cluster Kubernetes security tests (ANC-24), opt-in.

Gating mirrors ``test_kubernetes_e2e.py``: ``CODEFURY_K8S_E2E=1`` plus a
reachable kind cluster named ``codefury`` with the namespace deployed from
``deploy/kubernetes``. Network-isolation assertions additionally require
``CODEFURY_K8S_CNI_ENFORCED=1`` (a cluster whose CNI enforces NetworkPolicy,
i.e. Cilium or Calico — kind's default kindnet does not), because on an
unenforced CNI the policies are stored but traffic is not filtered. The
gVisor probe additionally requires ``CODEFURY_K8S_GVISOR=1`` and a node with
the runsc runtime. Set ``CODEFURY_K8S_TEST_IMAGE`` to the worker image loaded
into the cluster (defaults to the ANC-11 e2e image name).
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from uuid import uuid4

import pytest
from orchestrator.execution.kubernetes_client import KubectlClient, KubernetesError

CONTEXT = "kind-codefury"
NAMESPACE = "codefury-workers"
IMAGE = os.environ.get("CODEFURY_K8S_TEST_IMAGE", "codefury-worker:anc11")

pytestmark = [
    pytest.mark.kubernetes,
    pytest.mark.skipif(
        os.environ.get("CODEFURY_K8S_E2E") != "1",
        reason="set CODEFURY_K8S_E2E=1 to run real-cluster Kubernetes tests",
    ),
]


@pytest.fixture()
def cluster() -> KubectlClient:
    client = KubectlClient(context=CONTEXT, namespace=NAMESPACE, timeout_s=15)
    try:
        namespace = client.get("namespace", NAMESPACE)
    except Exception as exc:  # noqa: BLE001 - converted to skip below
        pytest.skip(f"Kubernetes cluster not reachable: {exc}")
    if namespace is None:
        pytest.skip(
            f"namespace {NAMESPACE} not applied; see deploy/kubernetes/README.md"
        )
    return client


def _can_i(client: KubectlClient, verb: str, resource: str, subject: str) -> bool:
    """Evaluate the *actual* restricted identity, not the admin kubeconfig."""
    try:
        client.run(
            [
                "auth",
                "can-i",
                verb,
                resource,
                f"--as={subject}",
                "--quiet",
            ]
        )
    except KubernetesError:
        return False
    return True


CONTROLLER = f"system:serviceaccount:{NAMESPACE}:codefury-controller"
WORKER = f"system:serviceaccount:{NAMESPACE}:codefury-worker"


def test_controller_identity_is_restricted(cluster: KubectlClient) -> None:
    assert _can_i(cluster, "create", "jobs.batch", CONTROLLER)
    assert _can_i(cluster, "get", "secrets/codefury-cache-token", CONTROLLER)
    assert not _can_i(cluster, "list", "secrets", CONTROLLER)
    assert not _can_i(cluster, "create", "clusterrolebindings.rbac", CONTROLLER)
    assert not _can_i(cluster, "create", "jobs.batch", WORKER)
    assert not _can_i(cluster, "get", "secrets/codefury-cache-token", WORKER)
    assert not _can_i(cluster, "list", "pods", WORKER)


def _wait_until(ready: Callable[[], bool], message: str, timeout_s: float = 120) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if ready():
            return
        time.sleep(1.0)
    pytest.fail(message)


def _probe_pod(name: str, *, runtime_class: str | None = None) -> dict:
    pod_spec: dict = {
        "serviceAccountName": "codefury-worker",
        "automountServiceAccountToken": False,
        "restartPolicy": "Never",
        "containers": [
            {
                "name": "probe",
                "image": IMAGE,
                "command": ["python", "-c", "import time; time.sleep(600)"],
                "securityContext": {
                    "allowPrivilegeEscalation": False,
                    "capabilities": {"drop": ["ALL"]},
                    "readOnlyRootFilesystem": True,
                    "runAsNonRoot": True,
                    "runAsUser": 10001,
                },
            }
        ],
    }
    if runtime_class:
        pod_spec["runtimeClassName"] = runtime_class
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": name,
            "labels": {"io.codefury.runtime": "kubernetes"},
        },
        "spec": pod_spec,
    }


def _start_probe(cluster: KubectlClient, name: str, **kwargs: object) -> str:
    cluster.apply(_probe_pod(name, **kwargs))  # type: ignore[arg-type]
    _wait_until(
        lambda: (cluster.get("pod", name) or {}).get("status", {}).get("phase")
        == "Running",
        f"probe pod {name} did not reach Running",
    )
    return name


@pytest.fixture()
def probe_pod(cluster: KubectlClient):
    name = f"cf-security-probe-{uuid4().hex[:8]}"
    _start_probe(cluster, name)
    yield name
    try:
        cluster.delete("pod", name)
    except KubernetesError:
        pass


def test_worker_pod_has_no_kubernetes_credentials(
    cluster: KubectlClient, probe_pod: str
) -> None:
    result = cluster.exec(
        probe_pod,
        ["python", "-c", "import os; print(os.path.exists('/var/run/secrets/kubernetes.io/serviceaccount/token'))"],
        timeout_s=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == b"False"
    # The host filesystem is not mounted into worker Pods.
    result = cluster.exec(
        probe_pod,
        ["python", "-c", "import os; print(os.path.exists('/host'))"],
        timeout_s=30,
    )
    assert result.stdout.strip() == b"False"


def test_worker_pod_network_isolation(cluster: KubectlClient, probe_pod: str) -> None:
    if os.environ.get("CODEFURY_K8S_CNI_ENFORCED") != "1":
        pytest.skip(
            "set CODEFURY_K8S_CNI_ENFORCED=1 on a cluster with Cilium/Calico "
            "enforcing NetworkPolicy (kindnet stores policies but does not "
            "enforce them)"
        )
    dns = cluster.exec(
        probe_pod,
        ["python", "-c", "import socket; print(socket.gethostbyname('kubernetes.default.svc.cluster.local'))"],
        timeout_s=30,
    )
    assert dns.returncode == 0, dns.stderr  # DNS egress is the allowed exception

    for host, port in (
        ("kubernetes.default.svc", 443),
        ("169.254.169.254", 80),
        ("example.com", 443),
    ):
        probe = cluster.exec(
            probe_pod,
            [
                "python",
                "-c",
                "import socket,sys; s=socket.socket(); s.settimeout(3);"
                f"sys.exit(0 if s.connect_ex(('{host}', {port})) == 0 else 1)",
            ],
            timeout_s=30,
        )
        assert probe.returncode != 0, f"{host}:{port} unexpectedly reachable"


def test_gvisor_probe_pod_runs(cluster: KubectlClient) -> None:
    if os.environ.get("CODEFURY_K8S_GVISOR") != "1":
        pytest.skip("set CODEFURY_K8S_GVISOR=1 on a cluster with runsc nodes")
    if cluster.get("runtimeclass", "gvisor") is None:
        pytest.skip("RuntimeClass gvisor not applied; see deploy/kubernetes/runtimeclass-gvisor.yaml")
    name = f"cf-gvisor-probe-{uuid4().hex[:8]}"
    try:
        _start_probe(cluster, name, runtime_class="gvisor")
        stored = cluster.get("pod", name) or {}
        assert stored.get("spec", {}).get("runtimeClassName") == "gvisor"
        result = cluster.exec(
            name,
            ["python", "-c", "print('sandbox-ok')"],
            timeout_s=30,
        )
        assert result.returncode == 0, result.stderr
        assert b"sandbox-ok" in result.stdout
    finally:
        try:
            cluster.delete("pod", name)
        except KubernetesError:
            pass
