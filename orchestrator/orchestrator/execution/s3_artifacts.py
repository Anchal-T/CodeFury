"""Optional S3 publication. Only the controller holds S3 credentials."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import urlsplit

from orchestrator.execution.artifacts import ArtifactError, ArtifactStore
from orchestrator.execution.executor import ExecutionResult

MAX_BYTES = 64 * 1024 * 1024
_FILES = {"result.json", "stdout.log", "stderr.log", "tests.log", "result.bundle"}


class StorageUnavailable(RuntimeError):
    """Do not confuse an inaccessible store with an absent object."""


class S3Artifacts:
    def __init__(self, client: Any, bucket: str, service_id: str) -> None:
        self.client = client
        self.bucket = bucket
        self.service_id = service_id
        self.prefix = f"codefury/v1/{service_id}"

    @classmethod
    def configured(cls, service_id: str) -> S3Artifacts | None:
        bucket = os.environ.get("CODEFURY_S3_BUCKET")
        endpoint = os.environ.get("CODEFURY_S3_ENDPOINT")
        if not bucket and not endpoint:
            return None
        if not bucket or not endpoint:
            raise ValueError("set both CODEFURY_S3_BUCKET and CODEFURY_S3_ENDPOINT")
        url = urlsplit(endpoint)
        if (
            not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
            or not (
                url.scheme == "https"
                or url.scheme == "http"
                and url.hostname in {"localhost", "127.0.0.1", "::1"}
            )
        ):
            raise ValueError("S3 requires HTTPS (except for loopback test servers)")
        from botocore.config import Config
        from botocore.session import get_session

        client = get_session().create_client(
            "s3",
            endpoint_url=endpoint,
            region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
            config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
        )
        return cls(client, bucket, service_id)

    @property
    def identity(self) -> str:
        return f"{self.client.meta.endpoint_url}/{self.bucket}/{self.prefix}"

    def _key(self, execution_id: str, name: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", execution_id):
            raise ArtifactError("invalid execution ID")
        return f"{self.prefix}/{execution_id}/{name}"

    def pointer(self, execution_id: str) -> Path:
        return Path("s3", self.bucket, self._key(execution_id, "manifest.json"))

    def upload_url(self, execution_id: str, ttl: int) -> str:
        return self.client.generate_presigned_url(
            "put_object",
            Params={
                "Bucket": self.bucket,
                "Key": self._key(execution_id, "staged"),
                "IfNoneMatch": "*",
            },
            ExpiresIn=min(ttl, 604800),
        )

    def published(self, execution_id: str) -> bool:
        return self._read(self._key(execution_id, "manifest.json")) is not None

    def publish_checkpoint(self, execution_id: str, metadata: bytes) -> None:
        self._create(self._key(execution_id, "checkpoint.json"), metadata)

    def checkpoint(self, execution_id: str) -> bytes | None:
        return self._read(self._key(execution_id, "checkpoint.json"))

    def staged(self, execution_id: str) -> bytes | None:
        return self._read(self._key(execution_id, "staged"))

    def _read(self, key: str) -> bytes | None:
        try:
            obj = self.client.get_object(Bucket=self.bucket, Key=key)
            with obj["Body"] as stream:
                data = stream.read(MAX_BYTES + 1)
        except self.client.exceptions.NoSuchKey:
            return None
        except Exception as exc:
            raise StorageUnavailable("S3 read failed") from exc
        if len(data) > MAX_BYTES:
            raise ArtifactError("S3 artifact exceeds size limit")
        if len(data) != obj["ContentLength"]:
            raise StorageUnavailable("incomplete S3 object read")
        return data

    def _create(self, key: str, data: bytes) -> None:
        if len(data) > MAX_BYTES:
            raise ArtifactError("S3 artifact exceeds size limit")
        try:
            self.client.put_object(Bucket=self.bucket, Key=key, Body=data, IfNoneMatch="*")
        except Exception as exc:
            status = (
                getattr(exc, "response", {}).get("ResponseMetadata", {}).get("HTTPStatusCode")
            )
            if status != 412:
                raise StorageUnavailable("S3 conditional write failed") from exc
            if self._read(key) != data:
                raise ArtifactError("conflicting immutable S3 publication") from exc

    def publish(self, result: ExecutionResult, bundle: bytes | None) -> Path:
        # Reuse the local format without relying on controller scratch
        # space after the manifest PUT.
        eid = result.execution_id
        manifest_key = self._key(eid, "manifest.json")
        with TemporaryDirectory() as scratch:
            directory = ArtifactStore(Path(scratch)).publish(result, bundle)
            manifest = (directory / "manifest.json").read_bytes()
            for name, digest in json.loads(manifest)["files"].items():
                key = self._key(eid, f"{digest}/{name}")
                self._create(key, (directory / name).read_bytes())
            self._create(manifest_key, manifest)
        return self.pointer(eid)

    def read(self, execution_id: str) -> tuple[ExecutionResult, bytes | None]:
        manifest = self._read(self._key(execution_id, "manifest.json"))
        if manifest is None:
            raise ArtifactError("missing S3 manifest")
        try:
            files = json.loads(manifest)["files"]
            if not isinstance(files, dict) or not set(files) <= _FILES:
                raise ValueError("invalid file list")
            with TemporaryDirectory() as scratch:
                store = ArtifactStore(Path(scratch))
                directory = store.root / execution_id
                directory.mkdir()
                (directory / "manifest.json").write_bytes(manifest)
                for name, digest in files.items():
                    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                        raise ValueError("invalid digest")
                    data = self._read(self._key(execution_id, f"{digest}/{name}"))
                    if data is None:
                        raise ArtifactError(f"missing S3 artifact: {name}")
                    (directory / name).write_bytes(data)
                return store.read(execution_id)
        except (KeyError, ValueError, TypeError) as exc:
            raise ArtifactError("invalid S3 artifact manifest") from exc
