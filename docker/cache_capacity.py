"""Serialize uploads and account for both staged and published bundles."""

from __future__ import annotations

import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX dev hosts
    fcntl = None  # type: ignore[assignment]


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


def _sweep_tmp(cache_dir: Path, *, max_age_s: float | None = 3600.0) -> None:
    tmp_dir = cache_dir / ".tmp"
    if not tmp_dir.is_dir():
        return
    cutoff = float('inf') if max_age_s is None else time.time() - max_age_s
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
    replacing: Path | None = None,
    *,
    exclude: Path | None = None,
) -> None:
    _sweep_tmp(cache_dir)
    candidates: list[tuple[Path, int]] = []
    total = _tmp_bytes(cache_dir, exclude)
    if incoming < 0 or total + incoming > max_bytes:
        raise ValueError("insufficient cache capacity for staging")
    for entry in _completed_entries(cache_dir):
        if entry == replacing:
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

    if total + incoming > max_bytes:
        raise ValueError("insufficient cache capacity")


@contextmanager
def publication_lock(root: Path) -> Iterator[None]:
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".publish.lock").open("a+") as stream:
        if fcntl is not None:
            fcntl.flock(stream, fcntl.LOCK_EX)
        yield


@contextmanager
def stage_upload(root: Path, max_bytes: int, stream: BinaryIO, size: int) -> Iterator[Path]:
    """Caller holds the publication lock through verification and rename."""
    _evict_to_fit(root, max_bytes, size)
    with tempfile.NamedTemporaryFile(dir=root / ".tmp", delete=False) as target:
        path = Path(target.name)
        try:
            remaining = size
            while remaining:
                chunk = stream.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise ValueError("incomplete cache upload")
                target.write(chunk)
                remaining -= len(chunk)
            target.close()
            yield path
        finally:
            target.close()
            path.unlink(missing_ok=True)
