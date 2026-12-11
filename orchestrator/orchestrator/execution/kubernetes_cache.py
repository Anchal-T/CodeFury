"""Node-local Git cache staging collaborator for the Kubernetes runtime."""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from orchestrator.config_models import KubernetesRuntimeConfig
from orchestrator.execution.executor import ExecutionRequest
from orchestrator.execution.kubernetes_client import (
    KubectlClient,
    KubernetesError,
    stderr_detail,
)
from orchestrator.execution.kubernetes_manifests import (
    BUNDLE_REMOTE_PATH,
    FETCH_UNPACK_SCRIPT,
    WORKSPACE_DIR,
)

logger = logging.getLogger(__name__)

_TOKEN_REMOTE = "/tmp/.cache-token"
CACHE_SERVER_SCRIPT = "/opt/codefury/cache_server.py"


@dataclass(frozen=True)
class CacheEndpoint:
    """A discovered same-node cache Pod and the URL workers fetch from it."""

    pod_name: str
    url: str


def repo_cache_key(repo_id: str) -> str:
    return hashlib.sha256(repo_id.encode("utf-8")).hexdigest()[:32]


def derive_cache_token(shared_secret: str, key: str) -> str:
    """Per-repository token derivation; must match cache_store.derive_token."""
    return hmac.new(
        shared_secret.encode("utf-8"), key.encode("utf-8"), hashlib.sha256
    ).hexdigest()


class NodeCacheStager:
    """Discover the same-node cache Pod, fetch cached bundles, populate misses."""

    def __init__(self, client: KubectlClient, config: KubernetesRuntimeConfig) -> None:
        self._client = client
        self._config = config

    def discover(self, pod_name: str) -> CacheEndpoint | None:
        try:
            worker = self._client.get("pod", pod_name)
            worker_node = ""
            if worker is not None:
                worker_node = str((worker.get("spec") or {}).get("nodeName") or "")
            if not worker_node:
                return None
            candidates = self._client.list("pod", selector="app=codefury-git-cache")
        except KubernetesError:
            return None
        for pod in candidates:
            metadata = pod.get("metadata") or {}
            if metadata.get("deletionTimestamp"):
                continue
            if str((pod.get("status") or {}).get("phase") or "") != "Running":
                continue
            if str((pod.get("spec") or {}).get("nodeName") or "") != worker_node:
                continue
            pod_ip = str((pod.get("status") or {}).get("podIP") or "")
            cache_pod_name = str(metadata.get("name") or "")
            if not pod_ip or not cache_pod_name:
                continue
            url = f"http://{pod_ip}:{self._config.cache_port}"
            return CacheEndpoint(pod_name=cache_pod_name, url=url)
        return None

    def _cache_token(self) -> str | None:
        try:
            secret = self._client.get("secret", self._config.cache_secret_name)
            if secret is None:
                return None
            raw = (secret.get("data") or {}).get("token")
            if not isinstance(raw, str) or not raw:
                return None
            decoded = base64.b64decode(raw, validate=True).decode("utf-8").strip()
        except Exception:
            return None
        return decoded or None

    def try_stage(
        self,
        pod_name: str,
        artifact_dir: Path,
        request: ExecutionRequest,
        discovered: CacheEndpoint | None,
    ) -> tuple[bool, CacheEndpoint | None]:
        if not self._config.cache_enabled:
            return False, discovered
        try:
            if discovered is None:
                discovered = self.discover(pod_name)
            if discovered is None:
                return False, None
            shared_token = self._cache_token()
            if shared_token is None:
                return False, discovered
            key = repo_cache_key(request.repo_id)
            derived = derive_cache_token(shared_token, key)
            handled = self._fetch_with_token(
                pod_name, artifact_dir, discovered.url, key, request.base_sha, derived
            )
            return handled, discovered
        except Exception:
            logger.debug(
                "cache stage failed; falling back to local bundle", exc_info=True
            )
            return False, discovered

    def _fetch_with_token(
        self,
        pod_name: str,
        artifact_dir: Path,
        url: str,
        key: str,
        base_sha: str,
        derived_token: str,
    ) -> bool:
        token_file = artifact_dir / "cache-token"
        token_file.write_text(derived_token, encoding="utf-8")
        token_copied = False
        try:
            self._client.cp_to_pod(
                pod_name, token_file, _TOKEN_REMOTE, timeout_s=30
            )
            token_copied = True
            result = self._client.exec(
                pod_name,
                [
                    "python",
                    "-",
                    url,
                    _TOKEN_REMOTE,
                    key,
                    base_sha,
                    BUNDLE_REMOTE_PATH,
                    WORKSPACE_DIR,
                ],
                input_bytes=FETCH_UNPACK_SCRIPT.encode("utf-8"),
                timeout_s=300,
            )
            return result.returncode == 0
        finally:
            token_file.unlink(missing_ok=True)
            if token_copied:
                try:
                    self._client.exec(
                        pod_name, ["rm", "-f", _TOKEN_REMOTE], timeout_s=30
                    )
                except Exception:
                    pass

    def populate(
        self,
        pod_name: str,
        request: ExecutionRequest,
        bundle_path: Path,
        *,
        digest: str,
        discovered: CacheEndpoint | None,
    ) -> None:
        if not self._config.cache_enabled:
            return
        try:
            if discovered is None:
                return
            key = repo_cache_key(request.repo_id)
            tmp_remote = f"/cache/.tmp/{uuid4().hex}.bundle"
            self._client.cp_to_pod(
                discovered.pod_name, bundle_path, tmp_remote, timeout_s=300
            )
            result = self._client.exec(
                discovered.pod_name,
                [
                    "python",
                    CACHE_SERVER_SCRIPT,
                    "publish",
                    tmp_remote,
                    key,
                    request.base_sha,
                    digest,
                ],
                timeout_s=300,
            )
            if result.returncode != 0:
                logger.warning(
                    "cache publish failed for repo %s sha %s (exit %s): %s",
                    request.repo_id,
                    request.base_sha,
                    result.returncode,
                    stderr_detail(result.stderr),
                )
        except Exception:
            logger.warning(
                "cache populate failed for repo %s sha %s",
                request.repo_id,
                request.base_sha,
                exc_info=True,
            )
