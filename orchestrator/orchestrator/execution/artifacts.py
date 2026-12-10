"""Atomic per-execution result, log, and reviewed-bundle artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from uuid import uuid4

from orchestrator.execution.executor import ExecutionResult
from orchestrator.execution.serialization import (
    execution_result_from_json,
    execution_result_to_json,
)


class ArtifactError(RuntimeError):
    """An execution artifact set is missing, incomplete, or inconsistent."""


class ArtifactStore:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def publish(
        self,
        result: ExecutionResult,
        bundle: bytes | None,
        *,
        replace_existing: bool = False,
    ) -> Path:
        target = self.root / result.execution_id
        if target.exists():
            try:
                existing = self.read(result.execution_id)
            except ArtifactError:
                if not replace_existing:
                    raise
            else:
                if existing[0] == result and existing[1] == bundle:
                    return target
                if not replace_existing:
                    raise ArtifactError(
                        f"artifact directory already differs for {result.execution_id}"
                    )

        stage = self.root / f".{result.execution_id}.{uuid4().hex}.tmp"
        stage.mkdir()
        try:
            files = {
                "result.json": json.dumps(
                    execution_result_to_json(result),
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8"),
                "stdout.log": result.stdout.encode("utf-8"),
                "stderr.log": result.stderr.encode("utf-8"),
                "tests.log": result.test_output.encode("utf-8"),
            }
            if bundle is not None:
                files["result.bundle"] = bundle
            manifest = {
                "execution_id": result.execution_id,
                "files": {name: self._digest(data) for name, data in files.items()},
            }
            for name, data in files.items():
                self._write_synced(stage / name, data)
            self._write_synced(
                stage / "manifest.json",
                json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode(
                    "utf-8"
                ),
            )
            self._sync_directory(stage)
            previous = self.root / f".{result.execution_id}.{uuid4().hex}.old"
            moved_previous = False
            try:
                if target.exists():
                    if not replace_existing:
                        raise ArtifactError(
                            f"artifact directory already exists for {result.execution_id}"
                        )
                    os.replace(target, previous)
                    moved_previous = True
                os.replace(stage, target)
                self._sync_directory(self.root)
            except Exception:
                if moved_previous and not target.exists():
                    os.replace(previous, target)
                raise
            if moved_previous:
                shutil.rmtree(previous, ignore_errors=True)
            return target
        except Exception:
            shutil.rmtree(stage, ignore_errors=True)
            raise

    def read(self, execution_id: str) -> tuple[ExecutionResult, bytes | None]:
        directory = self.root / execution_id
        try:
            if directory.is_symlink() or not directory.is_dir():
                raise ArtifactError("artifact path is not a regular directory")
            manifest_path = directory / "manifest.json"
            if manifest_path.is_symlink() or not manifest_path.is_file():
                raise ArtifactError(
                    "artifact manifest is missing or not a regular file"
                )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict) or set(manifest) != {
                "execution_id",
                "files",
            }:
                raise ArtifactError("artifact manifest has an invalid shape")
            if manifest.get("execution_id") != execution_id:
                raise ArtifactError("artifact execution ID does not match")
            files = manifest.get("files")
            required = {"result.json", "stdout.log", "stderr.log", "tests.log"}
            if not isinstance(files, dict) or not required.issubset(files):
                raise ArtifactError("artifact manifest is incomplete")
            allowed = {
                "result.json",
                "stdout.log",
                "stderr.log",
                "tests.log",
                "result.bundle",
            }
            if not set(files).issubset(allowed):
                unexpected = sorted(set(files) - allowed)
                raise ArtifactError(f"unexpected artifact files: {unexpected}")
            expected_names = set(files) | {"manifest.json"}
            entries = list(directory.iterdir())
            if any(entry.is_symlink() or not entry.is_file() for entry in entries):
                raise ArtifactError("artifact directory contains a non-regular file")
            if {entry.name for entry in entries} != expected_names:
                raise ArtifactError("artifact directory does not match its manifest")
            contents: dict[str, bytes] = {}
            for name, digest in files.items():
                data = (directory / name).read_bytes()
                if self._digest(data) != digest:
                    raise ArtifactError(f"artifact checksum mismatch for {name}")
                contents[name] = data
            result_payload = json.loads(contents["result.json"].decode("utf-8"))
            result = execution_result_from_json(result_payload)
            if result.execution_id != execution_id:
                raise ArtifactError("artifact result execution ID does not match")
            if (
                contents["stdout.log"].decode("utf-8") != result.stdout
                or contents["stderr.log"].decode("utf-8") != result.stderr
                or contents["tests.log"].decode("utf-8") != result.test_output
            ):
                raise ArtifactError("artifact logs do not match the execution result")
            bundle = contents.get("result.bundle")
            return result, bundle
        except ArtifactError:
            raise
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise ArtifactError(
                f"invalid artifact set for {execution_id}: {exc}"
            ) from exc

    @staticmethod
    def _digest(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def _write_synced(path: Path, data: bytes) -> None:
        with path.open("xb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())

    @staticmethod
    def _sync_directory(path: Path) -> None:
        if os.name == "nt":
            return
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
