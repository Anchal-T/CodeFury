"""Thin ``kubectl`` subprocess client scoped to one context and namespace."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, BinaryIO

__all__ = [
    "KubectlClient",
    "KubernetesError",
    "KubernetesTimeoutError",
    "OwnershipConflictError",
]

_ERROR_TAIL_CHARS = 500


class KubernetesError(RuntimeError):
    """Raised when kubectl cannot complete an API operation."""


class KubernetesTimeoutError(KubernetesError):
    """Raised when a kubectl invocation exceeds its timeout."""


class OwnershipConflictError(KubernetesError):
    """Raised when an existing object is owned by a different execution."""


def decode_output(data: bytes | str | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def stderr_detail(data: bytes | str | None) -> str:
    """Bounded single-line-ish failure detail extracted from captured stderr."""
    return decode_output(data).strip()[-500:]




class KubectlClient:
    """Run kubectl commands against a single context and namespace."""

    def __init__(
        self,
        *,
        context: str,
        namespace: str,
        kubectl_bin: str = "kubectl",
        timeout_s: float = 10.0,
    ) -> None:
        if not context or not context.strip():
            raise ValueError("kubernetes context is required")
        if not namespace or not namespace.strip():
            raise ValueError("kubernetes namespace is required")
        if not kubectl_bin or not kubectl_bin.strip():
            raise ValueError("kubectl_bin is required")
        if not timeout_s > 0:
            raise ValueError("timeout_s must be positive")
        self.context = context.strip()
        self.namespace = namespace.strip()
        self.kubectl_bin = kubectl_bin.strip()
        self.timeout_s = timeout_s

    def run(
        self,
        args: Sequence[str],
        *,
        input_bytes: bytes | None = None,
        timeout_s: float | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        result = self._execute(args, input_bytes=input_bytes, timeout_s=timeout_s)
        if result.returncode != 0:
            detail = decode_output(result.stderr).strip() or decode_output(result.stdout).strip()
            tail = detail[-_ERROR_TAIL_CHARS:]
            message = (
                f"kubectl {' '.join(args)} failed with exit code "
                f"{result.returncode}"
            )
            if tail:
                message += f": {tail}"
            raise KubernetesError(message)
        return result

    def apply(
        self, manifest: Mapping[str, Any]
    ) -> subprocess.CompletedProcess[bytes]:
        return self.run(
            ["apply", "-f", "-", "-o", "json"],
            input_bytes=json.dumps(manifest).encode("utf-8"),
        )

    def get(self, kind: str, name: str) -> dict[str, Any] | None:
        try:
            result = self.run(["get", kind, name, "-o", "json"])
        except KubernetesError as exc:
            if "not found" in str(exc).lower():
                return None
            raise
        return self._parse_json_object(
            result.stdout, operation=f"get {kind} {name}"
        )

    def list(
        self, kind: str, *, selector: str | None = None
    ) -> list[dict[str, Any]]:
        args = ["get", kind, "-o", "json"]
        if selector:
            args += ["-l", selector]
        result = self.run(args)
        parsed = self._parse_json_object(result.stdout, operation=f"get {kind}")
        items = parsed.get("items", [])
        if not isinstance(items, list):
            raise KubernetesError(
                f"kubectl get {kind} did not return an items list"
            )
        return items

    def delete(
        self,
        kind: str,
        name: str,
        *,
        uid: str | None = None,
    ) -> bool:
        """Delete an object, returning True only if it was present and deleted.

        ``kubectl delete`` has no UID precondition flag, so when ``uid`` is
        given the object's UID is verified immediately before deletion and
        a mismatch raises OwnershipConflictError without deleting.
        """
        if uid:
            existing = self.get(kind, name)
            if existing is None:
                return False
            actual_uid = str((existing.get("metadata") or {}).get("uid") or "")
            if actual_uid != uid:
                raise OwnershipConflictError(
                    f"{kind} {name} UID {actual_uid} does not match expected {uid}"
                )
        args = ["delete", kind, name, "--ignore-not-found"]
        result = self.run(args, timeout_s=max(60.0, self.timeout_s))
        return "deleted" in decode_output(result.stdout).lower()

    def exec(
        self,
        pod: str,
        argv: Sequence[str],
        *,
        input_bytes: bytes | None = None,
        input_file: Path | None = None,
        timeout_s: float | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        """Run a command in a pod without raising on a nonzero exit code."""
        if not pod or not pod.strip():
            raise ValueError("pod is required")
        if not argv:
            raise ValueError("argv is required")
        args = ["exec", pod]
        if input_file is not None:
            if input_bytes is not None:
                raise ValueError("choose one stdin source")
            with input_file.open("rb") as stream:
                return self._execute([*args, "-i", "--", *argv], input_bytes=None,
                                     input_stream=stream, timeout_s=timeout_s)
        if input_bytes is not None:
            args.append("-i")
        args += ["--", *argv]
        return self._execute(args, input_bytes=input_bytes, timeout_s=timeout_s)

    def cp_from_pod(
        self,
        pod: str,
        remote_path: str,
        local_path: Path,
        *,
        timeout_s: float | None = None,
    ) -> None:
        args = ["cp", f"{pod}:{remote_path}", str(local_path)]
        self.run(args, timeout_s=timeout_s)

    def cp_to_pod(
        self,
        pod: str,
        local_path: Path,
        remote_path: str,
        *,
        timeout_s: float | None = None,
    ) -> None:
        args = ["cp", str(local_path), f"{pod}:{remote_path}"]
        self.run(args, timeout_s=timeout_s)

    def _execute(
        self,
        args: Sequence[str],
        *,
        input_bytes: bytes | None,
        input_stream: BinaryIO | None = None,
        timeout_s: float | None,
    ) -> subprocess.CompletedProcess[bytes]:
        effective_timeout = self._effective_timeout(timeout_s)
        command = [
            self.kubectl_bin,
            "--context",
            self.context,
            "-n",
            self.namespace,
            *args,
        ]
        try:
            return subprocess.run(
                command,
                capture_output=True,
                timeout=effective_timeout,
                input=input_bytes,
                stdin=input_stream,
            )
        except subprocess.TimeoutExpired as exc:
            raise KubernetesTimeoutError(
                f"kubectl {' '.join(args[:2])} timed out after "
                f"{effective_timeout} seconds"
            ) from exc
        except OSError as exc:
            raise KubernetesError(
                f"failed to run kubectl binary {self.kubectl_bin!r}: {exc}"
            ) from exc

    def _effective_timeout(self, timeout_s: float | None) -> float:
        effective = self.timeout_s if timeout_s is None else timeout_s
        if not effective > 0:
            raise ValueError("timeout_s must be positive")
        return effective

    @staticmethod
    def _parse_json_object(
        stdout: bytes | str | None, *, operation: str
    ) -> dict[str, Any]:
        try:
            parsed = json.loads(decode_output(stdout))
        except ValueError as exc:
            raise KubernetesError(
                f"kubectl {operation} returned invalid JSON"
            ) from exc
        if not isinstance(parsed, dict):
            raise KubernetesError(
                f"kubectl {operation} did not return a JSON object"
            )
        return parsed
