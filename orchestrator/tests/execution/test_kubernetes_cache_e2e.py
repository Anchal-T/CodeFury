"""Real-cluster node-local Git cache E2E tests (ANC-12), opt-in.

Requires the kind-codefury cluster, the anc12 worker image loaded, and
TEST_POSTGRES_DSN. The DaemonSet and token Secret are applied by the
fixture when absent.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
import yaml

from orchestrator.execution.kubernetes_runtime import _repo_cache_key
from test_kubernetes_e2e import (
    _executor,
    _repo,
    _request,
    _service,
    _service_config,
    _wait_until,
    cluster_ok,  # noqa: F401  (fixture registration)
    pg_env,  # noqa: F401  (fixture registration)
    service_url,  # noqa: F401  (fixture registration)
)

pytestmark = [
    pytest.mark.kubernetes,
    pytest.mark.skipif(
        os.environ.get("CODEFURY_K8S_E2E") != "1",
        reason="set CODEFURY_K8S_E2E=1 to run real-cluster Kubernetes cache tests",
    ),
    pytest.mark.skipif(
        not os.environ.get("TEST_POSTGRES_DSN"),
        reason="TEST_POSTGRES_DSN is not configured",
    ),
]

_DAEMONSET = (
    Path(__file__).resolve().parents[3] / "deploy" / "kubernetes" / "git-cache-daemonset.yaml"
)


@pytest.fixture
def cache_setup(cluster_ok):
    client = cluster_ok
    if client.get("secret", "codefury-cache-token") is None:
        client.apply(
            {
                "apiVersion": "v1",
                "kind": "Secret",
                "metadata": {"name": "codefury-cache-token", "namespace": "codefury-workers"},
                "type": "Opaque",
                "stringData": {"token": uuid4().hex},
            }
        )
    manifest = yaml.safe_load(_DAEMONSET.read_text(encoding="utf-8"))
    client.apply(manifest)

    def cache_pod_running() -> bool:
        return any(
            str((pod.get("status") or {}).get("phase") or "") == "Running"
            for pod in client.list("pod", selector="app=codefury-git-cache")
        )

    _wait_until(cache_pod_running, "cache DaemonSet Pod never became Ready", timeout_s=180)
    return client


def _cache_pod_name(client) -> str:
    pods = client.list("pod", selector="app=codefury-git-cache")
    assert pods, "no cache pod"
    return str((pods[0].get("metadata") or {}).get("name") or "")


def _cache_health(client) -> dict:
    script = (
        "import json, urllib.request; "
        "print(urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=10).read().decode())"
    )
    result = client.exec(_cache_pod_name(client), ["python", "-c", script], timeout_s=30)
    assert result.returncode == 0, result.stderr[:400]
    return json.loads(result.stdout.decode("utf-8"))


def _submit_and_wait(executor, repo: Path, base_sha: str, task_id: str) -> str:
    handle = executor.submit(_request(repo, base_sha, task_id))
    return executor.wait(handle).state


def _assert_jobs_clean(client) -> None:
    _wait_until(lambda: client.list("jobs") == [], "Jobs leaked after cache test", timeout_s=120)


def test_cache_miss_then_hit(
    cache_setup, pg_env, tmp_path: Path, git_init, python_bin: str, service_url: str
) -> None:
    _schema, assignments, outbox, _state = pg_env
    repo, _worktrees, base_sha = _repo(tmp_path, git_init)
    config = _service_config(tmp_path, ["python", "/opt/codefury/fake_worker.py"])
    executor = _executor(tmp_path, repo, service_url, assignments, outbox)
    try:
        with httpx.Client(base_url=service_url, timeout=5, trust_env=False) as http:
            with _service(http, python_bin, repo, config):
                before = _cache_health(cache_setup)
                cold_t0 = time.monotonic()
                assert _submit_and_wait(executor, repo, base_sha, "cache-cold") == "succeeded"
                cold_s = time.monotonic() - cold_t0
                after_cold = _cache_health(cache_setup)
                warm_t0 = time.monotonic()
                assert _submit_and_wait(executor, repo, base_sha, "cache-warm") == "succeeded"
                warm_s = time.monotonic() - warm_t0
                after_warm = _cache_health(cache_setup)
    finally:
        executor.shutdown()
    print(f"cache cold={cold_s:.1f}s warm={warm_s:.1f}s health={after_warm}")
    assert after_cold["entries"] == before["entries"] + 1  # CLI publish runs in its own process; puts counter is per-process
    assert after_cold["misses"] >= before["misses"] + 1
    assert after_warm["hits"] >= after_cold["hits"] + 1
    assert after_warm["misses"] == after_cold["misses"]
    entry_size = after_cold["bytes"] - before["bytes"]
    assert entry_size > 0
    assert after_warm["bytes_served"] == after_cold["bytes_served"] + entry_size
    _assert_jobs_clean(cache_setup)


def test_concurrent_cold_misses_publish_one_entry(
    cache_setup, pg_env, tmp_path: Path, git_init, python_bin: str, service_url: str
) -> None:
    _schema, assignments, outbox, _state = pg_env
    repo, _worktrees, base_sha = _repo(tmp_path, git_init)
    config = _service_config(tmp_path, ["python", "/opt/codefury/fake_worker.py"])
    executor = _executor(tmp_path, repo, service_url, assignments, outbox)
    results: list[str] = []
    errors: list[BaseException] = []

    def run_one(task_id: str) -> None:
        try:
            results.append(_submit_and_wait(executor, repo, base_sha, task_id))
        except BaseException as exc:  # noqa: BLE001 - asserted below
            errors.append(exc)

    try:
        with httpx.Client(base_url=service_url, timeout=5, trust_env=False) as http:
            with _service(http, python_bin, repo, config):
                before = _cache_health(cache_setup)
                threads = [
                    threading.Thread(target=run_one, args=(f"conc-cache-{i}",))
                    for i in range(3)
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=600)
                after = _cache_health(cache_setup)
    finally:
        executor.shutdown()
    assert errors == [], errors
    assert results == ["succeeded"] * 3
    assert after["entries"] == before["entries"] + 1
    _assert_jobs_clean(cache_setup)


def test_corrupt_entry_falls_back_and_repopulates(
    cache_setup, pg_env, tmp_path: Path, git_init, python_bin: str, service_url: str
) -> None:
    _schema, assignments, outbox, _state = pg_env
    repo, _worktrees, base_sha = _repo(tmp_path, git_init)
    config = _service_config(tmp_path, ["python", "/opt/codefury/fake_worker.py"])
    executor = _executor(tmp_path, repo, service_url, assignments, outbox)
    try:
        with httpx.Client(base_url=service_url, timeout=5, trust_env=False) as http:
            with _service(http, python_bin, repo, config):
                assert _submit_and_wait(executor, repo, base_sha, "cache-seed") == "succeeded"
                key = _repo_cache_key(str(repo.resolve()))
                entry = f"/cache/{key}/{base_sha}.bundle"
                corrupt = cache_setup.exec(
                    _cache_pod_name(cache_setup),
                    ["python", "-c", f"open({entry!r}, 'wb').write(b'garbage-not-a-bundle')"],
                    timeout_s=30,
                )
                assert corrupt.returncode == 0, corrupt.stderr[:300]
                assert _submit_and_wait(executor, repo, base_sha, "cache-repaired") == "succeeded"
                # Repopulated: a further submit now hits the repaired entry.
                hits_before = _cache_health(cache_setup)["hits"]
                assert _submit_and_wait(executor, repo, base_sha, "cache-repaired-2") == "succeeded"
                assert _cache_health(cache_setup)["hits"] > hits_before
    finally:
        executor.shutdown()
    _assert_jobs_clean(cache_setup)


def test_cache_pod_deletion_falls_back(
    cache_setup, pg_env, tmp_path: Path, git_init, python_bin: str, service_url: str
) -> None:
    _schema, assignments, outbox, _state = pg_env
    repo, _worktrees, base_sha = _repo(tmp_path, git_init)
    config = _service_config(tmp_path, ["python", "/opt/codefury/fake_worker.py"])
    executor = _executor(tmp_path, repo, service_url, assignments, outbox)
    try:
        with httpx.Client(base_url=service_url, timeout=5, trust_env=False) as http:
            with _service(http, python_bin, repo, config):
                cache_setup.delete("pod", _cache_pod_name(cache_setup))
                assert _submit_and_wait(executor, repo, base_sha, "cache-nopod") == "succeeded"
    finally:
        executor.shutdown()
    _assert_jobs_clean(cache_setup)


def test_foreign_key_entry_never_serves_own_task(
    cache_setup, pg_env, tmp_path: Path, git_init, python_bin: str, service_url: str
) -> None:
    import hashlib

    _schema, assignments, outbox, _state = pg_env
    repo, _worktrees, base_sha = _repo(tmp_path, git_init)
    config = _service_config(tmp_path, ["python", "/opt/codefury/fake_worker.py"])
    executor = _executor(tmp_path, repo, service_url, assignments, outbox)
    try:
        with httpx.Client(base_url=service_url, timeout=5, trust_env=False) as http:
            with _service(http, python_bin, repo, config):
                assert _submit_and_wait(executor, repo, base_sha, "cache-iso-seed") == "succeeded"
                own_key = _repo_cache_key(str(repo.resolve()))
                foreign_key = hashlib.sha256(b"other-repo").hexdigest()[:32]
                plant = cache_setup.exec(
                    _cache_pod_name(cache_setup),
                    [
                        "python", "-c",
                        f"import pathlib, shutil; "
                        f"src = pathlib.Path('/cache/{own_key}/{base_sha}.bundle'); "
                        f"dst = pathlib.Path('/cache/{foreign_key}/{base_sha}.bundle'); "
                        f"dst.parent.mkdir(parents=True, exist_ok=True); "
                        f"shutil.copyfile(src, dst)",
                    ],
                    timeout_s=30,
                )
                assert plant.returncode == 0, plant.stderr[:300]
                before = _cache_health(cache_setup)
                assert _submit_and_wait(executor, repo, base_sha, "cache-iso-second") == "succeeded"
                after = _cache_health(cache_setup)
                # Second submit hit its OWN repo entry; foreign entry untouched.
                assert after["hits"] > before["hits"]
                check = cache_setup.exec(
                    _cache_pod_name(cache_setup),
                    ["python", "-c", f"import pathlib; print(pathlib.Path('/cache/{foreign_key}/{base_sha}.bundle').is_file())"],
                    timeout_s=30,
                )
                assert check.stdout.decode().strip() == "True"
    finally:
        executor.shutdown()
    _assert_jobs_clean(cache_setup)
