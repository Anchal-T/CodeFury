"""Node-local Git bundle cache storage: verified publish, LRU eviction, tokens."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, BinaryIO

from cache_capacity import _completed_entries, _evict_to_fit, publication_lock, stage_upload

DEFAULT_CACHE_DIR = "/cache"
DEFAULT_CACHE_MAX_BYTES = 2147483648
DEFAULT_CACHE_PORT = 8080
_KEY_RE = re.compile(r"[0-9a-fA-F]{32}")
_SHA_RE = re.compile(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})")
_SHA256_RE = re.compile(r"[0-9a-fA-F]{64}")
_HASH_CHUNK_SIZE = 1024 * 1024


def validate_key(key: str) -> str:
    if not isinstance(key, str) or _KEY_RE.fullmatch(key) is None:
        raise ValueError(f"invalid cache key: {key!r}")
    return key.lower()


def validate_sha(sha: str) -> str:
    if not isinstance(sha, str) or _SHA_RE.fullmatch(sha) is None:
        raise ValueError(f"invalid sha: {sha!r}")
    return sha.lower()


def derive_token(shared_secret: str, key: str) -> str:
    """Per-repository token derivation; must match derive_cache_token."""
    return hmac.new(
        shared_secret.encode("utf-8"), key.encode("utf-8"), hashlib.sha256
    ).hexdigest()


def _validate_expected_sha256(expected_sha256: str) -> str:
    if not isinstance(expected_sha256, str) or _SHA256_RE.fullmatch(expected_sha256) is None:
        raise ValueError(f"invalid expected_sha256: {expected_sha256!r}")
    return expected_sha256.lower()


def hash_stream(stream: BinaryIO) -> str:
    digest = hashlib.sha256()
    while chunk := stream.read(_HASH_CHUNK_SIZE):
        digest.update(chunk)
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hash_stream(stream)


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


def _verify_git_bundle(source: Path, cache_dir: Path, sha: str) -> None:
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
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout).strip()
                raise ValueError(f"git bundle verify failed: {detail}")
            heads = subprocess.run(
                ["git", "bundle", "list-heads", str(source)],
                cwd=Path(scratch),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
    except OSError as exc:
        raise ValueError(f"git bundle verify failed: {exc}") from exc
    advertised = {
        parts[0].lower()
        for line in (heads.stdout or "").splitlines()
        if len(parts := line.split()) == 2
    }
    if sha.lower() not in advertised:
        raise ValueError(f"bundle does not advertise claimed SHA {sha!r}")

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
    """Thread-safe cache directory with hit/miss/bytes-served counters."""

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
        self._hits = 0
        self._misses = 0
        self._bytes_served = 0
        self._counter_lock = threading.Lock()
        self._publish_lock = threading.Lock()

    @classmethod
    def from_env(cls) -> CacheStore:
        return cls(_env_cache_dir(), _env_max_bytes(), _env_token())

    def _snapshot(self) -> tuple[int, int, int]:
        with self._counter_lock:
            return self._hits, self._misses, self._bytes_served

    def record_hit(self, size: int = 0) -> None:
        with self._counter_lock:
            self._hits += 1
            self._bytes_served += size

    def record_miss(self) -> None:
        with self._counter_lock:
            self._misses += 1

    def publish(
        self, *, key: str, sha: str, expected_sha256: str, tmp_path: Path
    ) -> int:
        with self._publish_lock, publication_lock(self.cache_dir):
            try:
                return self._publish_locked(key, sha, expected_sha256, tmp_path)
            finally:
                tmp_path.unlink(missing_ok=True)

    def upload(
        self, stream: BinaryIO, size: int, key: str, sha: str, expected_sha256: str
    ) -> int:
        with self._publish_lock, publication_lock(self.cache_dir):
            with stage_upload(self.cache_dir, self.max_bytes, stream, size) as source:
                return self._publish_locked(key, sha, expected_sha256, source)

    def _publish_locked(self, key: str, sha: str, digest: str, source: Path) -> int:
        final = self.entry_path(key, sha)
        expected = _validate_expected_sha256(digest)
        actual = sha256_file(source)
        if not hmac.compare_digest(actual, expected):
            raise ValueError(f"sha256 mismatch: expected {expected}, got {actual}")
        _verify_git_bundle(source, self.cache_dir, sha)
        size = source.stat().st_size
        _evict_to_fit(self.cache_dir, self.max_bytes, size, final, exclude=source)
        final.parent.mkdir(parents=True, exist_ok=True)
        os.replace(source, final)
        os.utime(final, None)
        return size

    def entry_path(self, key: str, sha: str) -> Path:
        return self.cache_dir / validate_key(key) / f"{validate_sha(sha)}.bundle"

    def is_authorized(self, candidate: str | None, key: str) -> bool:
        """Accept only the per-repository HMAC-derived token for ``key``."""
        if not self.token or candidate is None:
            return False
        derived = derive_token(self.token, key)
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
        hits, misses, bytes_served = self._snapshot()
        return {
            "status": "ok",
            "entries": live,
            "bytes": total,
            "hits": hits,
            "misses": misses,
            "bytes_served": bytes_served,
        }


