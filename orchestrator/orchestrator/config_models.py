"""Typed configuration values shared by the loader and execution backends."""

from __future__ import annotations

import os
import re
import ssl
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

DEFAULT_WORKER_COMMAND = ["zcode"]
DEFAULT_HARNESS = "cli"
DEFAULT_TEST_COMMAND = [sys.executable, "-m", "pytest", "-q"]
DEFAULT_WORKER_TIMEOUT_S = 1800.0
PYTEST_NO_TESTS_EXIT_CODE = 5
DEFAULT_FORBIDDEN_GLOBS = [".env*", "*secret*", "config.yaml"]

RuntimeKind = Literal["process", "docker", "kubernetes"]
DockerNetwork = Literal["none"]
StorageBackend = Literal["sqlite", "postgres"]


@dataclass
class DockerRuntimeConfig:
    image: str = "codefury-worker:dev"
    cpu_limit: float = 2.0
    memory_limit_mb: int = 1024
    network: DockerNetwork = "none"


_CPU_QUANTITY_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)(m)?$")
_MEMORY_QUANTITY_RE = re.compile(
    r"^([0-9]+(?:\.[0-9]+)?)(Ki|Mi|Gi|Ti|Pi|Ei|k|M|G|T|P|E)?$"
)
_MEMORY_FACTORS = {
    "Ki": 1024,
    "Mi": 1024**2,
    "Gi": 1024**3,
    "Ti": 1024**4,
    "Pi": 1024**5,
    "Ei": 1024**6,
    "k": 1000,
    "M": 1000**2,
    "G": 1000**3,
    "T": 1000**4,
    "P": 1000**5,
    "E": 1000**6,
}


def parse_cpu_millicores(quantity: str) -> int:
    match = _CPU_QUANTITY_RE.fullmatch(quantity.strip())
    if match is None:
        raise ValueError(f"invalid CPU quantity: {quantity!r}")
    value = float(match.group(1))
    return int(round(value if match.group(2) else value * 1000))


def parse_memory_bytes(quantity: str) -> int:
    match = _MEMORY_QUANTITY_RE.fullmatch(quantity.strip())
    if match is None:
        raise ValueError(f"invalid memory quantity: {quantity!r}")
    factor = _MEMORY_FACTORS.get(match.group(2) or "", 1)
    return int(round(float(match.group(1)) * factor))


@dataclass
class KubernetesRuntimeConfig:
    context: str | None = None
    namespace: str | None = None
    image: str = "codefury-worker:dev"
    # Retained for compatibility; the emptyDir-based runtime ignores it.
    storage_class: str | None = None
    workspace_size: str = "1Gi"
    cpu_request: str = "250m"
    cpu_limit: str = "1"
    memory_request: str = "256Mi"
    memory_limit: str = "1Gi"
    ephemeral_storage: str | None = None
    poll_interval_s: float = 1.0
    api_timeout_s: float = 10.0
    termination_grace_s: int = 30
    pull_policy: str = "IfNotPresent"
    kubectl_bin: str = "kubectl"
    #: Optional RuntimeClass for worker Pods (e.g. gVisor ``runsc``); the
    #: cluster must provide it (see deploy/kubernetes/runtimeclass-gvisor.yaml).
    runtime_class: str | None = None
    #: Fail explicitly when the configured RuntimeClass is unavailable.
    require_runtime_class: bool = False
    cache_enabled: bool = True
    cache_secret_name: str = "codefury-cache-token"
    cache_port: int = 8080


ENV_FULL_TOKEN = "CODEFURY_WORKER_TOKEN"
ENV_READ_TOKEN = "CODEFURY_WORKER_READ_TOKEN"

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def is_loopback_host(hostname: str | None) -> bool:
    return hostname is not None and hostname.lower() in LOOPBACK_HOSTS


@dataclass(frozen=True)
class WorkerEndpoint:
    scheme: str
    hostname: str
    port: int

    @property
    def is_loopback(self) -> bool:
        return is_loopback_host(self.hostname)

    @property
    def requires_authentication(self) -> bool:
        """Non-loopback endpoints must carry service credentials."""
        return not self.is_loopback


def validate_worker_endpoint(base_url: str, *, label: str) -> WorkerEndpoint:
    """Validate a Worker Service origin under the ANC-24 transport rules.

    HTTPS is accepted for any host. HTTP is accepted only for loopback
    hosts. Credentials in the URL, paths beyond the root, queries, and
    fragments are rejected so configuration stays a plain origin.
    """
    try:
        parsed = urlsplit(base_url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as err:
        raise ValueError(f"{label} must be a valid worker endpoint URL") from err
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or hostname is None:
        raise ValueError(f"{label} must use http or https with a hostname")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{label} must not include credentials")
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        raise ValueError(
            f"{label} must be an origin URL without a path, query, or fragment"
        )
    if scheme == "http" and not is_loopback_host(hostname):
        raise ValueError(
            f"{label} must use HTTPS for non-loopback hosts; "
            "plain HTTP is restricted to loopback development"
        )
    if port is None:
        port = 443 if scheme == "https" else 80
    return WorkerEndpoint(scheme=scheme, hostname=hostname.lower(), port=port)


def resolve_named_token(env_name: str | None) -> str | None:
    """Return the stripped token named by ``env_name`` or ``None`` when unset."""
    if not env_name:
        return None
    value = os.environ.get(env_name, "").strip()
    return value or None


@dataclass(frozen=True)
class WorkerEndpointCredentials:
    """The one place a worker endpoint's token source and TLS trust live.

    Owns env-token resolution, the Authorization header, httpx TLS
    verification settings, and the env names that must be scrubbed from
    worker subprocesses — so adding/renaming a token variable touches
    this type plus config, not every call site.
    """

    token_env: str | None = None
    tls_ca_file: str | None = None

    def env_names_to_scrub(self) -> frozenset[str]:
        names = {ENV_FULL_TOKEN, ENV_READ_TOKEN}
        if self.token_env:
            names.add(self.token_env)
        return frozenset(names)

    def resolve_token(self) -> str | None:
        return resolve_named_token(self.token_env or ENV_FULL_TOKEN)

    def token_for(self, endpoint: WorkerEndpoint) -> str | None:
        """Resolve the token, failing fast when the endpoint requires one."""
        token = self.resolve_token()
        if endpoint.requires_authentication and not token:
            env_name = self.token_env or ENV_FULL_TOKEN
            raise ValueError(
                f"worker endpoint requires service authentication: set {env_name} "
                f"in the coordinator environment"
            )
        return token

    def authorization_headers(self, token: str | None) -> dict[str, str]:
        if not token:
            return {}
        return {"Authorization": f"Bearer {token}"}

    def verify(self) -> ssl.SSLContext:
        """TLS context for httpx; verification itself is never optional."""
        if self.tls_ca_file:
            return ssl.create_default_context(cafile=self.tls_ca_file)
        return ssl.create_default_context()


@dataclass
class WorkerNodeConfig:
    node_id: str
    base_url: str
    #: Environment variable holding this node's service token (ANC-24).
    #: Required for non-loopback endpoints; loopback nodes may omit it.
    auth_token_env: str | None = None
    #: Optional CA bundle file for this node's HTTPS endpoint.
    tls_ca_file: str | None = None

    @property
    def credentials(self) -> WorkerEndpointCredentials:
        return WorkerEndpointCredentials(
            token_env=self.auth_token_env, tls_ca_file=self.tls_ca_file
        )


def canonical_worker_endpoint_key(base_url: str) -> tuple[str, str, int]:
    """Return the canonical origin key for a Worker Service URL."""
    parsed = urlsplit(base_url)
    hostname = parsed.hostname
    if hostname is None:
        raise ValueError("worker node URL must include a hostname")
    hostname = hostname.lower()
    if hostname == "localhost":
        hostname = "127.0.0.1"
    port = parsed.port
    if port is None:
        port = 80 if parsed.scheme.lower() == "http" else 443
    return parsed.scheme.lower(), hostname, port


@dataclass
class ExecutionConfig:
    #: Which adapter dispatches executions: local process pool, Worker Service, or nodes.
    executor: str = "local"
    remote_url: str = "http://127.0.0.1:8765"
    #: Environment variable holding the single-remote service token (ANC-24).
    #: Required when remote_url is a non-loopback HTTPS endpoint.
    remote_token_env: str = "CODEFURY_WORKER_TOKEN"
    #: Optional CA bundle for the single-remote HTTPS endpoint.
    remote_tls_ca_file: str | None = None
    nodes: list[WorkerNodeConfig] = field(default_factory=list)

    @property
    def remote_credentials(self) -> WorkerEndpointCredentials:
        return WorkerEndpointCredentials(
            token_env=self.remote_token_env or None,
            tls_ca_file=self.remote_tls_ca_file,
        )

    def credential_env_names(self) -> frozenset[str]:
        """Every env var name holding a configured worker-service credential."""
        names = set(self.remote_credentials.env_names_to_scrub())
        for node in self.nodes:
            names.update(node.credentials.env_names_to_scrub())
        return frozenset(names)
    health_timeout_s: float = 2.0
    remote_request_timeout_s: float = 10.0
    remote_poll_interval_s: float = 0.25
    remote_recovery_deadline_s: float = 60.0
    remote_max_backoff_s: float = 5.0
    #: Environment for the service-side worker and tests: process or Docker.
    runtime: RuntimeKind = "process"
    docker: DockerRuntimeConfig = field(default_factory=DockerRuntimeConfig)
    kubernetes: KubernetesRuntimeConfig = field(
        default_factory=KubernetesRuntimeConfig
    )
    #: Which registered runner backend executes worker tasks (Phase 9).
    harness: str = DEFAULT_HARNESS
    #: Argv template for the worker harness; a ``{prompt}`` placeholder is
    #: substituted in place, otherwise the prompt is appended as last argv.
    worker_command: list[str] = field(
        default_factory=lambda: list(DEFAULT_WORKER_COMMAND)
    )
    test_command: list[str] = field(default_factory=lambda: list(DEFAULT_TEST_COMMAND))
    worker_timeout_s: float = DEFAULT_WORKER_TIMEOUT_S


@dataclass
class PathsConfig:
    workspaces: Path = Path("./workspaces")
    domains: Path = Path("./domains")
    db: Path = Path("./data/orchestrator.db")
    execution_db: Path = Path("./data/worker-executions.db")
    assignment_db: Path = Path("./data/worker-assignments.db")
    logs: Path = Path("./logs")


@dataclass
class StorageConfig:
    """Backend for shared orchestrator state; SQLite remains the local default."""

    backend: StorageBackend = "sqlite"
    postgres_dsn: str | None = None


@dataclass
class ConcurrencyConfig:
    max_workers: int = 3
    global_slots: int | None = None
    project_slots: int | None = None


@dataclass
class BudgetsConfig:
    """Per-level token caps; ``None`` disables that level's cap."""

    worker_tokens: int | None = 50000
    manager_tokens: int | None = 150000
    domain_lead_tokens: int | None = 300000
    architect_tokens: int | None = 500000


@dataclass
class RetryConfig:
    max_worker_retries: int = 2
    max_manager_escalations: int = 1
    max_reconcile_attempts: int = 1


@dataclass
class CriticConfig:
    """Deterministic report-critic settings."""

    enabled: bool = True
    strict: bool = False
    max_changed_files: int = 20
    forbidden_globs: list[str] = field(
        default_factory=lambda: list(DEFAULT_FORBIDDEN_GLOBS)
    )


@dataclass
class Config:
    storage: StorageConfig = field(default_factory=StorageConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    concurrency: ConcurrencyConfig = field(default_factory=ConcurrencyConfig)
    retries: RetryConfig = field(default_factory=RetryConfig)
    budgets: BudgetsConfig = field(default_factory=BudgetsConfig)
    critic: CriticConfig = field(default_factory=CriticConfig)
