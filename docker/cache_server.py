"""Node-local Git bundle cache HTTP server and CLI (storage in cache_store)."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlparse

from cache_store import (
    CacheStore,
    _env_port,
    _sweep_tmp,
)

DEFAULT_CACHE_PORT = 8080
_CHUNK_SIZE = 256 * 1024
_HASH_CHUNK_SIZE = 1024 * 1024
_USAGE = "usage: cache_server.py [serve | publish <tmp_path> <key> <sha> <expected_sha256>]"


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



def serve(
    host: str = "0.0.0.0",
    port: int | None = None,
    store: CacheStore | None = None,
) -> None:
    if store is None:
        store = CacheStore.from_env()
        _sweep_tmp(store.cache_dir, max_age_s=None)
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
