"""Typed configuration values shared by the loader and execution backends."""

from __future__ import annotations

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

RuntimeKind = Literal["process", "docker"]
DockerNetwork = Literal["none"]
StorageBackend = Literal["sqlite", "postgres"]


@dataclass
class DockerRuntimeConfig:
    image: str = "codefury-worker:dev"
    cpu_limit: float = 2.0
    memory_limit_mb: int = 1024
    network: DockerNetwork = "none"


@dataclass
class WorkerNodeConfig:
    node_id: str
    base_url: str


def canonical_worker_endpoint_key(base_url: str) -> tuple[str, str, int]:
    """Return the canonical origin key for a loopback Worker Service URL."""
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
    nodes: list[WorkerNodeConfig] = field(default_factory=list)
    health_timeout_s: float = 2.0
    remote_request_timeout_s: float = 10.0
    remote_poll_interval_s: float = 0.25
    remote_recovery_deadline_s: float = 60.0
    remote_max_backoff_s: float = 5.0
    #: Environment for the service-side worker and tests: process or Docker.
    runtime: RuntimeKind = "process"
    docker: DockerRuntimeConfig = field(default_factory=DockerRuntimeConfig)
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
