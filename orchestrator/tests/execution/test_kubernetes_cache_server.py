"""Unit tests for the node-local Git cache server (no cluster)."""

from __future__ import annotations

import hashlib
import hmac
import os
import time
import importlib.util
import json
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path
from uuid import uuid4

import pytest

_CACHE_SERVER = Path(__file__).resolve().parents[3] / "docker" / "cache_server.py"
import sys as _sys

_sys.path.insert(0, str(_CACHE_SERVER.parent))
_spec = importlib.util.spec_from_file_location("cache_server", _CACHE_SERVER)
assert _spec is not None and _spec.loader is not None
cache_server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cache_server)

_KEY = "ab" * 16


def _git(args: list[str], cwd: Path) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=str(cwd), capture_output=True, text=True, shell=False
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


@pytest.fixture
def bundle_path(tmp_path: Path, git_init) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    git_init(repo)
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    _git(["add", "README.md"], cwd=repo)
    _git(["commit", "-m", "init"], cwd=repo)
    sha = _git(["rev-parse", "HEAD"], cwd=repo)
    bundle = tmp_path / "base.bundle"
    _git(["bundle", "create", str(bundle), "HEAD"], cwd=repo)
    return bundle, sha


def _copy_of(bundle: Path, tmp_path: Path) -> Path:
    copy = tmp_path / f"stage-{uuid4().hex}.bundle"
    copy.write_bytes(bundle.read_bytes())
    return copy


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_publish_lookup_and_health(tmp_path: Path, bundle_path: tuple[Path, str]) -> None:
    bundle, sha = bundle_path
    store = cache_server.CacheStore(cache_dir=tmp_path / "cache", token="t")
    stored = store.publish(
        key=_KEY, sha=sha, expected_sha256=_digest(bundle), tmp_path=_copy_of(bundle, tmp_path)
    )
    assert stored == bundle.stat().st_size
    found = store.entry_path(_KEY, sha)
    assert found.is_file() and found.read_bytes() == bundle.read_bytes()
    health = store.health()
    assert health["entries"] == 1 and health["bytes"] == stored
    assert health["hits"] == 0 and health["misses"] == 0 and "puts" not in health
    assert not store.entry_path(_KEY, "0" * 40).is_file()


def test_publish_rejects_bad_digest_and_corrupt_bundle(
    tmp_path: Path, bundle_path: tuple[Path, str]
) -> None:
    bundle, sha = bundle_path
    store = cache_server.CacheStore(cache_dir=tmp_path / "cache", token="t")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        store.publish(key=_KEY, sha=sha, expected_sha256="0" * 64, tmp_path=_copy_of(bundle, tmp_path))
    garbage = tmp_path / "garbage.bundle"
    garbage.write_bytes(b"not a bundle at all" * 16)
    with pytest.raises(ValueError):
        store.publish(
            key=_KEY, sha=sha, expected_sha256=_digest(garbage), tmp_path=garbage
        )
    assert store.health()["entries"] == 0


def test_publish_rejects_oversize_entry(tmp_path: Path, bundle_path: tuple[Path, str]) -> None:
    bundle, sha = bundle_path
    store = cache_server.CacheStore(
        cache_dir=tmp_path / "cache", max_bytes=8, token="t"
    )
    with pytest.raises(ValueError, match="capacity"):
        store.publish(key=_KEY, sha=sha, expected_sha256=_digest(bundle), tmp_path=_copy_of(bundle, tmp_path))


def test_eviction_keeps_newest_within_capacity(
    tmp_path: Path, bundle_path: tuple[Path, str]
) -> None:
    bundle, sha = bundle_path
    repo = tmp_path / "repo"
    (repo / "second.txt").write_text("second\n", encoding="utf-8")
    _git(["add", "second.txt"], cwd=repo)
    _git(["commit", "-m", "second"], cwd=repo)
    other_sha = _git(["rev-parse", "HEAD"], cwd=repo)
    bundle2 = tmp_path / "base2.bundle"
    _git(["bundle", "create", str(bundle2), "HEAD"], cwd=repo)
    size = max(bundle.stat().st_size, bundle2.stat().st_size)
    store = cache_server.CacheStore(
        cache_dir=tmp_path / "cache", max_bytes=size + 16, token="t"
    )
    store.publish(key=_KEY, sha=sha, expected_sha256=_digest(bundle), tmp_path=_copy_of(bundle, tmp_path))
    store.publish(key=_KEY, sha=other_sha, expected_sha256=_digest(bundle2), tmp_path=_copy_of(bundle2, tmp_path))
    assert not store.entry_path(_KEY, sha).is_file()
    assert store.entry_path(_KEY, other_sha).is_file()
    assert store.health()["bytes"] <= size + 16


def test_concurrent_publish_same_key_is_atomic(
    tmp_path: Path, bundle_path: tuple[Path, str]
) -> None:
    bundle, sha = bundle_path
    store = cache_server.CacheStore(cache_dir=tmp_path / "cache", token="t")
    digest = _digest(bundle)
    errors: list[BaseException] = []

    def publish() -> None:
        try:
            copy = tmp_path / f"copy-{uuid4().hex}.bundle"
            copy.write_bytes(bundle.read_bytes())
            store.publish(key=_KEY, sha=sha, expected_sha256=digest, tmp_path=copy)
        except BaseException as exc:  # noqa: BLE001 - asserted below
            errors.append(exc)

    threads = [threading.Thread(target=publish) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert errors == []
    found = store.entry_path(_KEY, sha)
    assert found.is_file() and _digest(found) == digest
    assert store.health()["entries"] == 1


@pytest.fixture
def http_server(tmp_path: Path, bundle_path: tuple[Path, str]):
    bundle, sha = bundle_path
    store = cache_server.CacheStore(cache_dir=tmp_path / "cache", token="sekret")
    store.publish(key=_KEY, sha=sha, expected_sha256=_digest(bundle), tmp_path=_copy_of(bundle, tmp_path))
    server = cache_server.create_server("127.0.0.1", 0, store)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, store, sha, bundle.read_bytes()
    finally:
        server.shutdown()
        server.server_close()


def _get(url: str, token: str | None = None) -> tuple[int, dict, bytes]:
    request = urllib.request.Request(url)
    if token is not None:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def test_http_health_hit_miss_and_auth(http_server) -> None:
    server, _store, sha, payload = http_server
    base = f"http://127.0.0.1:{server.server_address[1]}"
    status, _headers, body = _get(f"{base}/health")
    assert status == 200 and json.loads(body)["status"] == "ok"

    status, _h, _b = _get(f"{base}/bundles/{_KEY}/{sha}")
    assert status == 401
    status, _h, _b = _get(f"{base}/bundles/{_KEY}/{sha}", token="wrong")
    assert status == 401

    _hmac = hmac
    derived = _hmac.new(b"sekret", _KEY.encode(), hashlib.sha256).hexdigest()
    status, _h, _b = _get(f"{base}/bundles/{_KEY}/{sha}", token="sekret")
    assert status == 401  # master shared token alone no longer authorizes
    status, headers, body = _get(f"{base}/bundles/{_KEY}/{sha}", token=derived)
    assert status == 200
    assert body == payload
    assert headers.get("X-Content-Sha256") == hashlib.sha256(payload).hexdigest()

    status, _h, _b = _get(f"{base}/bundles/{_KEY}/{'0' * 40}", token=derived)
    assert status == 404
    bad_key_token = _hmac.new(b"sekret", b"nothex", hashlib.sha256).hexdigest()
    status, _h, _b = _get(f"{base}/bundles/nothex/{sha}", token=bad_key_token)
    assert status == 400


def test_store_creates_staging_dir(tmp_path: Path) -> None:
    store = cache_server.CacheStore(cache_dir=tmp_path / "cache", token="t")
    assert (tmp_path / "cache" / ".tmp").is_dir()
    assert store.health()["entries"] == 0


def test_publish_failure_removes_staged_tmp(
    tmp_path: Path, bundle_path: tuple[Path, str]
) -> None:
    bundle, sha = bundle_path
    store = cache_server.CacheStore(cache_dir=tmp_path / "cache", token="t")
    staged = _copy_of(bundle, tmp_path)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        store.publish(key=_KEY, sha=sha, expected_sha256="0" * 64, tmp_path=staged)
    assert not staged.exists()


def test_per_repo_derived_token_isolates_keys(
    tmp_path: Path, bundle_path: tuple[Path, str]
) -> None:
    import hmac as hmac_module

    bundle, sha = bundle_path
    store = cache_server.CacheStore(cache_dir=tmp_path / "cache", token="shared-secret")
    store.publish(
        key=_KEY, sha=sha, expected_sha256=_digest(bundle),
        tmp_path=_copy_of(bundle, tmp_path),
    )
    derived = hmac_module.new(b"shared-secret", _KEY.encode(), hashlib.sha256).hexdigest()
    assert store.is_authorized(derived, _KEY) is True
    assert store.is_authorized(derived, "cd" * 16) is False
    assert store.is_authorized("shared-secret", _KEY) is False  # master token alone no longer authorizes


def test_stale_tmp_swept_on_publish(tmp_path: Path, bundle_path: tuple[Path, str]) -> None:
    bundle, sha = bundle_path
    store = cache_server.CacheStore(cache_dir=tmp_path / "cache", token="t")
    stale = tmp_path / "cache" / ".tmp" / "stale.bundle"
    stale.write_bytes(b"stale")
    old = time.time() - 7200
    os.utime(stale, (old, old))
    store.publish(
        key=_KEY, sha=sha, expected_sha256=_digest(bundle),
        tmp_path=_copy_of(bundle, tmp_path),
    )
    assert not stale.exists()


def test_token_derivation_matches_cross_boundary_vector(tmp_path: Path) -> None:
    """Controller and cache-server derivations must never drift apart.

    The two processes cannot share code (host package vs in-Pod script),
    so both derive_token implementations are pinned to one golden vector.
    """
    import cache_store

    from orchestrator.execution.kubernetes_cache import derive_cache_token

    secret = "test-shared-secret"
    expected = "ff71e58e432c92efd3dd028e0db24297803792c761fe26444d6d6cb204d77df5"
    assert cache_store.derive_token(secret, _KEY) == expected
    assert derive_cache_token(secret, _KEY) == expected
    store = cache_server.CacheStore(cache_dir=tmp_path / "cache", token=secret)
    assert store.is_authorized(expected, _KEY) is True


def test_staging_pressure_blocks_upload_and_publication(tmp_path: Path, bundle_path) -> None:
    from io import BytesIO

    bundle, sha = bundle_path
    data = bundle.read_bytes()
    store = cache_server.CacheStore(tmp_path / "cache", max_bytes=len(data) * 3 // 2)
    staged = _copy_of(bundle, store.cache_dir / ".tmp")
    upload = BytesIO(data)
    with pytest.raises(ValueError, match="capacity"):
        store.upload(upload, len(data), _KEY, sha, _digest(bundle))
    assert upload.tell() == 0
    with pytest.raises(ValueError, match="capacity"):
        store.publish(key=_KEY, sha=sha, expected_sha256=_digest(bundle),
                      tmp_path=_copy_of(bundle, store.cache_dir / ".tmp"))
    assert not store.entry_path(_KEY, sha).exists()
    staged.unlink()
    with pytest.raises(ValueError, match="incomplete"):
        store.upload(BytesIO(data[:-1]), len(data), _KEY, sha, _digest(bundle))
    assert not list((store.cache_dir / ".tmp").iterdir())
    assert store.upload(upload, len(data), _KEY, sha, _digest(bundle)) == len(data)
