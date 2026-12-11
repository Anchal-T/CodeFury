"""Node-local Git bundle cache: atomic publish, LRU eviction, token-gated reads."""

from __future__ import annotations

import hashlib
try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX dev hosts
    fcntl = None  # type: ignore[assignment]
import hmac
import time
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlparse

DEFAULT_CACHE_DIR = "/cache"
DEFAULT_CACHE_MAX_BYTES = 2147483648
DEFAULT_CACHE_PORT = 8080
_CHUNK_SIZE = 256 * 1024
_HASH_CHUNK_SIZE = 1024 * 1024
_KEY_RE = re.compile(r"[0-9a-fA-F]{32}")
_SHA_RE = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})")
_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")
_USAGE = "usage: cache_server.py [serve | publish <tmp_path> <key> <sha> <expected_sha256>]"


def validate_key(key: str) -> str:
    if not isinstance(key, str) or _KEY_RE.fullmatch(key) is None:
        raise ValueError(f"invalid cache key: {key!r}")
    return key.lower()


def validate_sha(sha: str) -> str:
    if not isinstance(sha, str) or _SHA_RE.fullmatch(sha) is None:
        raise ValueError(f"invalid sha: {sha!r}")
    return sha.lower()


def _validate_expected_sha256(expected_sha256: str) -> str:
    if not isinstance(expected_sha256, str) or _SHA256_RE.fullmatch(expected_sha256) is None:
        raise ValueError(f"invalid expected_sha256: {expected_sha256!r}")
    return expected_sha256.lower()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(_HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _completed_entries(cache_dir: Path) -> list[Path]:
    if not cache_dir.is_dir():
        return []
    entries: list[Path] = []
    for subdir in cache_dir.iterdir():
        if subdir.name == ".tmp" or not subdir.is_dir():
            continue
        entries.extend(p for p in subdir.glob("*.bundle") if p.is_file())

    def mtime(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    return sorted(entries, key=lambda p: (mtime(p), str(p)))


def _tmp_bytes(cache_dir: Path, exclude: Path | None) -> int:
    tmp_dir = cache_dir / ".tmp"
    if not tmp_dir.is_dir():
        return 0
    total = 0
    for child in tmp_dir.iterdir():
        if child == exclude or not child.is_file():
            continue
        try:
            total += child.stat().st_size
        except OSError:
            continue
    return total


def _sweep_stale_tmp(cache_dir: Path, *, max_age_s: float = 3600.0) -> None:
    tmp_dir = cache_dir / ".tmp"
    if not tmp_dir.is_dir():
        return
    cutoff = time.time() - max_age_s
    for child in tmp_dir.iterdir():
        try:
            if child.is_file() and child.stat().st_mtime < cutoff:
                child.unlink(missing_ok=True)
        except OSError:
            continue


def _evict_to_fit(
    cache_dir: Path,
    max_bytes: int,
    incoming: int,
    keep_key: str,
    keep_sha: str,
    *,
    exclude: Path | None = None,
) -> None:
    keep_name = f"{keep_sha}.bundle"
    _sweep_stale_tmp(cache_dir)
    candidates: list[tuple[Path, int]] = []
    total = _tmp_bytes(cache_dir, exclude)
    for entry in _completed_entries(cache_dir):
        if entry.parent.name == keep_key and entry.name == keep_name:
            continue
        try:
            size = entry.stat().st_size
        except OSError:
            continue
        candidates.append((entry, size))
        total += size
    for victim, victim_size in candidates:
        if total + incoming <= max_bytes:
            break
        try:
            victim.unlink()
        except FileNotFoundError:
            pass
        total -= victim_size

def _run_bundle_verify(
    source: Path, cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "bundle", "verify", str(source)],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _verify_git_bundle(source: Path, cache_dir: Path) -> None:
    # `git bundle verify` fails outside a repository even for self-contained
    # bundles, so always verify inside a scratch repo under .tmp/.
    staging = cache_dir / ".tmp"
    staging.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="verify-", dir=staging) as scratch:
            init = subprocess.run(
                ["git", "init", "-q", scratch],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if init.returncode != 0:
                detail = (init.stderr or init.stdout).strip()
                raise ValueError(f"git bundle verify failed: {detail}")
            proc = _run_bundle_verify(source, cwd=Path(scratch))
    except OSError as exc:
        raise ValueError(f"git bundle verify failed: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise ValueError(f"git bundle verify failed: {detail}")

def publish_bundle(
    cache_dir: Path,
    max_bytes: int,
    *,
    key: str,
    sha: str,
    expected_sha256: str,
    tmp_path: Path,
) -> int:
    """Publish a staged bundle under an inter-process lock.

    The staged file is always consumed (moved) on success or removed
    on failure, so interrupted publishes never leak staging bytes.
    """
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    lock_stream = (root / ".publish.lock").open("a+")
    try:
        if fcntl is not None:
            fcntl.flock(lock_stream, fcntl.LOCK_EX)
        try:
            return _publish_bundle_inner(
                cache_dir,
                max_bytes,
                key=key,
                sha=sha,
                expected_sha256=expected_sha256,
                tmp_path=tmp_path,
            )
        except BaseException:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except OSError:
                pass
            raise
    finally:
        lock_stream.close()

def _publish_bundle_inner(
    cache_dir: Path,
    max_bytes: int,
    *,
    key: str,
    sha: str,
    expected_sha256: str,
    tmp_path: Path,
) -> int:
    normalized_key = validate_key(key)
    normalized_sha = validate_sha(sha)
    expected = _validate_expected_sha256(expected_sha256)
    if max_bytes < 0:
        raise ValueError("max_bytes must be non-negative")
    root = Path(cache_dir)
    source = Path(tmp_path)
    if not source.is_file():
        raise ValueError(f"tmp bundle not found: {source}")
    actual = sha256_file(source)
    if not hmac.compare_digest(actual, expected):
        raise ValueError(f"sha256 mismatch: expected {expected}, got {actual}")
    _verify_git_bundle(source, root)
    size = source.stat().st_size
    if size > max_bytes:
        raise ValueError("entry exceeds cache capacity")
    final = root / normalized_key / f"{normalized_sha}.bundle"
    _evict_to_fit(root, max_bytes, size, normalized_key, normalized_sha, exclude=source)
    final.parent.mkdir(parents=True, exist_ok=True)
    os.replace(source, final)
    os.utime(final, None)
    return size


def _env_cache_dir() -> Path:
    return Path(os.environ.get("CODEFURY_CACHE_DIR") or DEFAULT_CACHE_DIR)


def _parse_env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"invalid {name}: {raw!r}") from None
    return value


def _env_max_bytes() -> int:
    value = _parse_env_int("CODEFURY_CACHE_MAX_BYTES", DEFAULT_CACHE_MAX_BYTES)
    if value < 0:
        raise ValueError("CODEFURY_CACHE_MAX_BYTES must be non-negative")
    return value


def _env_port() -> int:
    value = _parse_env_int("CODEFURY_CACHE_PORT", DEFAULT_CACHE_PORT)
    if not 0 <= value <= 65535:
        raise ValueError(f"invalid CODEFURY_CACHE_PORT: {value}")
    return value


def _env_token() -> str | None:
    return os.environ.get("CODEFURY_CACHE_TOKEN") or None


class CacheStore:
    """Thread-safe cache directory with hit/miss/put counters."""

    def __init__(
        self,
        cache_dir: Path | str,
        max_bytes: int = DEFAULT_CACHE_MAX_BYTES,
        token: str | None = None,
    ) -> None:
        if max_bytes < 0:
            raise ValueError("max_bytes must be non-negative")
        self.cache_dir = Path(cache_dir)
        (self.cache_dir / ".tmp").mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_bytes)
        self.token = token or None
        self._counters: dict[str, int] = {"hits": 0, "misses": 0, "bytes_served": 0}
        self._counter_lock = threading.Lock()
        self._publish_lock = threading.Lock()

    @classmethod
    def from_env(cls) -> CacheStore:
        return cls(_env_cache_dir(), _env_max_bytes(), _env_token())

    def _snapshot(self) -> dict[str, int]:
        with self._counter_lock:
            return dict(self._counters)

    def record_hit(self, size: int = 0) -> None:
        with self._counter_lock:
            self._counters["hits"] += 1
            self._counters["bytes_served"] += size

    def record_miss(self) -> None:
        with self._counter_lock:
            self._counters["misses"] += 1

    def publish(
        self, *, key: str, sha: str, expected_sha256: str, tmp_path: Path
    ) -> int:
        with self._publish_lock:
            size = publish_bundle(
                self.cache_dir,
                self.max_bytes,
                key=key,
                sha=sha,
                expected_sha256=expected_sha256,
                tmp_path=tmp_path,
            )
        return size

    def entry_path(self, key: str, sha: str) -> Path:
        return self.cache_dir / validate_key(key) / f"{validate_sha(sha)}.bundle"

    def lookup(self, key: str, sha: str) -> Path | None:
        try:
            entry = self.entry_path(key, sha)
        except ValueError:
            return None
        if entry.is_file():
            self.record_hit()
            return entry
        self.record_miss()
        return None

    def is_authorized(self, candidate: str | None, key: str = "") -> bool:
        """Accept the shared token or its per-repository derived token."""
        if not self.token or candidate is None:
            return False
        if hmac.compare_digest(
            candidate.encode("utf-8"), self.token.encode("utf-8")
        ):
            return True
        derived = hmac.new(
            self.token.encode("utf-8"), key.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        return hmac.compare_digest(
            candidate.encode("utf-8"), derived.encode("utf-8")
        )

    def health(self) -> dict[str, Any]:
        entries = _completed_entries(self.cache_dir)
        total = 0
        live = 0
        for entry in entries:
            try:
                total += entry.stat().st_size
                live += 1
            except OSError:
                continue
        counters = self._snapshot()
        return {
            "status": "ok",
            "entries": live,
            "bytes": total,
            "hits": counters["hits"],
            "misses": counters["misses"],
            "bytes_served": counters["bytes_served"],
        }


def _hash_and_rewind(stream: BinaryIO) -> str | None:
    digest = hashlib.sha256()
    try:
        while chunk := stream.read(_HASH_CHUNK_SIZE):
            digest.update(chunk)
        stream.seek(0)
    except OSError:
        return None
    return digest.hexdigest()


class CacheRequestHandler(BaseHTTPRequestHandler):
    server_version = "CodeFuryCache/1.0"

    def log_message(self, format: str, *args: object) -> None:
        return None

    def _store(self) -> CacheStore:
        store = getattr(self.server, "store", None)
        if not isinstance(store, CacheStore):
            raise RuntimeError("cache store is not configured on the server")
        return store

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _is_authorized(self, store: CacheStore, key: str) -> bool:
        authorization = self.headers.get("Authorization")
        if not authorization:
            return False
        parts = authorization.split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return False
        return store.is_authorized(parts[1].strip(), key)

    def do_GET(self) -> None:
        store = self._store()
        path = urlparse(self.path).path
        if path == "/health":
            self._send_json(200, store.health())
            return
        parts = [segment for segment in path.split("/") if segment]
        if len(parts) == 3 and parts[0] == "bundles":
            self._handle_bundle(parts[1], parts[2])
            return
        self._send_json(404, {"error": "not found"})

    def _handle_bundle(self, raw_key: str, raw_sha: str) -> None:
        store = self._store()
        if not store.token:
            self._send_json(503, {"error": "cache token not configured"})
            return
        if not self._is_authorized(store, raw_key):
            self._send_json(401, {"error": "unauthorized"})
            return
        try:
            entry = store.entry_path(raw_key, raw_sha)
        except ValueError:
            self._send_json(400, {"error": "invalid key or sha"})
            return
        try:
            fd = os.open(entry, os.O_RDONLY)
        except FileNotFoundError:
            store.record_miss()
            self._send_json(404, {"error": "bundle not found"})
            return
        except OSError:
            self._send_json(500, {"error": "internal error"})
            return
        try:
            with os.fdopen(fd, "rb") as stream:
                size = os.fstat(stream.fileno()).st_size
                digest = _hash_and_rewind(stream)
                try:
                    os.utime(entry, None)
                except OSError:
                    pass
                store.record_hit(size)
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(size))
                if digest:
                    self.send_header("X-Content-Sha256", digest)
                self.end_headers()
                while chunk := stream.read(_CHUNK_SIZE):
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            return


class CacheHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], store: CacheStore) -> None:
        self.store = store
        super().__init__(server_address, CacheRequestHandler)


def create_server(
    host: str = "0.0.0.0",
    port: int = DEFAULT_CACHE_PORT,
    store: CacheStore | None = None,
) -> CacheHTTPServer:
    return CacheHTTPServer((host, port), store if store is not None else CacheStore.from_env())



def _sweep_tmp(cache_dir: Path) -> None:
    """Remove staged leftovers from interrupted publishes at server startup."""
    tmp_dir = cache_dir / ".tmp"
    if not tmp_dir.is_dir():
        return
    for child in tmp_dir.iterdir():
        try:
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
        except OSError:
            pass


def serve(
    host: str = "0.0.0.0",
    port: int | None = None,
    store: CacheStore | None = None,
) -> None:
    if store is None:
        store = CacheStore.from_env()
        _sweep_tmp(store.cache_dir)
    server = create_server(host, _env_port() if port is None else port, store)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] == "serve":
        if len(args) > 1:
            print(_USAGE, file=sys.stderr)
            return 2
        try:
            serve()
        except (OSError, ValueError) as exc:
            print(f"cache_server: {exc}", file=sys.stderr)
            return 2
        return 0
    if args[0] == "publish":
        if len(args) != 5:
            print(_USAGE, file=sys.stderr)
            return 2
        _, tmp_path, key, sha, expected = args
        try:
            size = CacheStore.from_env().publish(
                key=key,
                sha=sha,
                expected_sha256=expected,
                tmp_path=Path(tmp_path),
            )
        except (OSError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(size)
        return 0
    if args[0] in ("-h", "--help", "help") and len(args) == 1:
        print(_USAGE)
        return 0
    print(_USAGE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
