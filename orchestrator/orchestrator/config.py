"""Typed loading of config.yaml (plan §8) with cross-platform defaults.

The worker harness is injectable three ways, lowest priority first:
built-in ``DEFAULT_WORKER_COMMAND`` < config.yaml ``execution.worker_command``
(the legacy ``zcode_command`` key still works) < the ``WORKER_CMD`` (legacy
``ZCODE_CMD``) environment variable.
"""

from __future__ import annotations

import logging
import math
import os
import re
import shlex
from pathlib import Path
from typing import cast

import yaml

from orchestrator.config_models import (
    DEFAULT_FORBIDDEN_GLOBS,
    DEFAULT_HARNESS,
    DEFAULT_TEST_COMMAND,
    DEFAULT_WORKER_COMMAND,
    DEFAULT_WORKER_TIMEOUT_S,
    BudgetsConfig,
    ConcurrencyConfig,
    Config,
    CriticConfig,
    DockerNetwork,
    DockerRuntimeConfig,
    ExecutionConfig,
    KubernetesRuntimeConfig,
    PathsConfig,
    RetryConfig,
    RuntimeKind,
    StorageBackend,
    StorageConfig,
    WorkerNodeConfig,
    canonical_worker_endpoint_key,
    parse_cpu_millicores,
    parse_memory_bytes,
)
from orchestrator.execution.service_auth import validate_worker_endpoint

logger = logging.getLogger(__name__)


def _as_list(value: object) -> list[str] | None:
    """Parse a command value into argv tokens.

    Strings go through shlex so quoted arguments (spaces inside one token)
    survive. Note: POSIX shlex treats backslashes as escapes — on Windows,
    prefer yaml list-form for paths with backslashes.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return shlex.split(value)
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    raise ValueError("command must be a string or a list of arguments")


def _positive_float(
    section: dict, key: str, default: float, *, prefix: str = "execution"
) -> float:
    """Coerce a config value to a positive finite float, naming the key."""
    raw = section.get(key, default)
    try:
        value = float(raw)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{prefix}.{key} must be a number, got {raw!r}") from err
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"{prefix}.{key} must be a positive finite number, got {raw!r}"
        )
    return value


def _validate_worker_node_url(url: str, node_id: str) -> None:
    """Require a worker origin URL under the ANC-24 transport rules.

    HTTPS is accepted for any host; plain HTTP only for loopback hosts.
    The shared validator owns the details; the label keeps node context.
    """
    validate_worker_endpoint(url, label=f"execution.nodes URL for {node_id!r}")


def _worker_nodes(value: object) -> list[WorkerNodeConfig]:
    if not isinstance(value, list):
        raise ValueError("execution.nodes must be a list")

    nodes: list[WorkerNodeConfig] = []
    node_ids: set[str] = set()
    endpoint_ids: dict[tuple[str, str, int], str] = {}
    for index, raw in enumerate(value):
        if not isinstance(raw, dict):
            raise ValueError(f"execution.nodes[{index}] must be a mapping")
        node_id = raw.get("id")
        url = raw.get("url")
        if not isinstance(node_id, str) or not node_id.strip():
            raise ValueError(f"execution.nodes[{index}].id must be a nonempty string")
        if not isinstance(url, str) or not url.strip():
            raise ValueError(f"execution.nodes[{index}].url must be a nonempty string")
        node_id = node_id.strip()
        url = url.strip()
        if node_id in node_ids:
            raise ValueError(f"execution.nodes contains duplicate node ID {node_id!r}")
        _validate_worker_node_url(url, node_id)
        endpoint_key = canonical_worker_endpoint_key(url)
        if endpoint_key in endpoint_ids:
            raise ValueError(
                "execution.nodes contains duplicate endpoint for node IDs "
                f"{endpoint_ids[endpoint_key]!r} and {node_id!r}"
            )
        token_env = raw.get("token_env")
        if token_env is not None and (
            not isinstance(token_env, str) or not token_env.strip()
        ):
            raise ValueError(
                f"execution.nodes[{index}].token_env must be a nonempty string"
            )
        tls_ca_file = raw.get("tls_ca_file")
        if tls_ca_file is not None and (
            not isinstance(tls_ca_file, str) or not tls_ca_file.strip()
        ):
            raise ValueError(
                f"execution.nodes[{index}].tls_ca_file must be a nonempty string"
            )
        nodes.append(
            WorkerNodeConfig(
                node_id=node_id,
                base_url=url.rstrip("/"),
                auth_token_env=token_env.strip() if token_env else None,
                tls_ca_file=tls_ca_file.strip() if tls_ca_file else None,
            )
        )
        node_ids.add(node_id)
        endpoint_ids[endpoint_key] = node_id
    return nodes


def _runtime_kind(value: object) -> RuntimeKind:
    runtime = str(value).lower()
    if runtime not in {"process", "docker", "kubernetes"}:
        raise ValueError(
            "execution.runtime must be 'process', 'docker', or 'kubernetes', "
            f"got {runtime!r}"
        )
    return cast(RuntimeKind, runtime)


_QUANTITY_RE = re.compile(
    r"^(0|[1-9][0-9]*)(\.[0-9]+)?(n|u|m|k|M|G|T|P|E|Ki|Mi|Gi|Ti|Pi|Ei)?$"
)


def _quantity(section: dict, key: str, default: str, *, prefix: str) -> str:
    raw = section.get(key, default)
    value = str(raw).strip()
    if not _QUANTITY_RE.fullmatch(value) or float(
        re.match(r"^[0-9]+(\.[0-9]+)?", value).group(0)  # type: ignore[union-attr]
    ) <= 0:
        raise ValueError(
            f"{prefix}.{key} must be a positive Kubernetes quantity, got {raw!r}"
        )
    return value


def _optional_str(section: dict, key: str, *, prefix: str) -> str | None:
    raw = section.get(key)
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{prefix}.{key} must be a nonempty string")
    return raw.strip()


def _kubernetes_config(section: dict, *, runtime: RuntimeKind) -> KubernetesRuntimeConfig:
    prefix = "execution.kubernetes"
    cache_enabled_raw = section.get("cache_enabled", True)
    if not isinstance(cache_enabled_raw, bool):
        raise ValueError(
            f"{prefix}.cache_enabled must be a boolean, got {cache_enabled_raw!r}"
        )
    cache_secret_name_raw = section.get(
        "cache_secret_name", KubernetesRuntimeConfig.cache_secret_name
    )
    if not isinstance(cache_secret_name_raw, str) or not cache_secret_name_raw.strip():
        raise ValueError(
            f"{prefix}.cache_secret_name must be a nonempty string, "
            f"got {cache_secret_name_raw!r}"
        )
    cache_port = _positive_int(section, "cache_port", 8080, prefix=prefix)
    if cache_port > 65535:
        raise ValueError(
            f"{prefix}.cache_port must be <= 65535, got {cache_port}"
        )
    require_runtime_class_raw = section.get("require_runtime_class", False)
    if not isinstance(require_runtime_class_raw, bool):
        raise ValueError(
            f"{prefix}.require_runtime_class must be a boolean, "
            f"got {require_runtime_class_raw!r}"
        )
    config = KubernetesRuntimeConfig(
        context=_optional_str(section, "context", prefix=prefix),
        namespace=_optional_str(section, "namespace", prefix=prefix),
        image=str(section.get("image", "codefury-worker:dev")).strip()
        or KubernetesRuntimeConfig.image,
        storage_class=_optional_str(section, "storage_class", prefix=prefix),
        workspace_size=_quantity(section, "workspace_size", "1Gi", prefix=prefix),
        cpu_request=_quantity(section, "cpu_request", "250m", prefix=prefix),
        cpu_limit=_quantity(section, "cpu_limit", "1", prefix=prefix),
        memory_request=_quantity(section, "memory_request", "256Mi", prefix=prefix),
        memory_limit=_quantity(section, "memory_limit", "1Gi", prefix=prefix),
        ephemeral_storage=(
            _quantity(section, "ephemeral_storage", "1Gi", prefix=prefix)
            if "ephemeral_storage" in section
            else None
        ),
        poll_interval_s=_positive_float(
            section, "poll_interval_s", 1.0, prefix=prefix
        ),
        api_timeout_s=_positive_float(section, "api_timeout_s", 10.0, prefix=prefix),
        termination_grace_s=_positive_int(
            section, "termination_grace_s", 30, prefix=prefix
        ),
        pull_policy=str(section.get("pull_policy", "IfNotPresent")).strip()
        or "IfNotPresent",
        kubectl_bin=str(section.get("kubectl_bin", "kubectl")).strip() or "kubectl",
        runtime_class=_optional_str(section, "runtime_class", prefix=prefix),
        require_runtime_class=require_runtime_class_raw,
        cache_enabled=cache_enabled_raw,
        cache_secret_name=cache_secret_name_raw.strip(),
        cache_port=cache_port,
    )
    if parse_cpu_millicores(config.cpu_request) > parse_cpu_millicores(
        config.cpu_limit
    ):
        raise ValueError(
            "execution.kubernetes.cpu_request must not exceed cpu_limit"
        )
    if parse_memory_bytes(config.memory_request) > parse_memory_bytes(
        config.memory_limit
    ):
        raise ValueError(
            "execution.kubernetes.memory_request must not exceed memory_limit"
        )
    if config.require_runtime_class and not config.runtime_class:
        raise ValueError(
            "execution.kubernetes.require_runtime_class needs "
            "execution.kubernetes.runtime_class to name the required RuntimeClass"
        )
    if runtime == "kubernetes":
        if not config.context:
            raise ValueError(
                "execution.kubernetes.context is required when "
                "execution.runtime is 'kubernetes' (explicit cluster targeting)"
            )
        if not config.namespace:
            raise ValueError(
                "execution.kubernetes.namespace is required when "
                "execution.runtime is 'kubernetes'"
            )
    return config


def _docker_network(value: object) -> DockerNetwork:
    if not isinstance(value, str) or value.lower() != "none":
        raise ValueError(
            "execution.docker.network must be 'none' until controlled networking is implemented"
        )
    return "none"


def _positive_int(section: dict, key: str, default: int, *, prefix: str) -> int:
    raw = section.get(key, default)
    if isinstance(raw, bool):
        raise ValueError(f"{prefix}.{key} must be an integer, got {raw!r}")
    try:
        value = int(raw)
    except (TypeError, ValueError, OverflowError) as err:
        raise ValueError(f"{prefix}.{key} must be an integer, got {raw!r}") from err
    if not isinstance(raw, str) and raw != value:
        raise ValueError(f"{prefix}.{key} must be an integer, got {raw!r}")
    if value <= 0:
        raise ValueError(f"{prefix}.{key} must be a positive integer, got {value}")
    return value


def _token_cap(section: dict, key: str, default: int | None) -> int | None:
    """Coerce a budget cap to a non-negative int; explicit null = no cap.

    A missing key falls back to the tuned default; an explicit ``null``
    deliberately disables the cap — the two must stay distinguishable.
    """
    if key not in section:
        return default
    raw = section[key]
    if raw is None:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError) as err:
        raise ValueError(f"budgets.{key} must be an integer, got {raw!r}") from err
    if value < 0:
        raise ValueError(
            f"budgets.{key} must be >= 0 (or null for no cap), got {value}"
        )
    return value


def load_config(path: Path | None = None) -> Config:
    """Load config.yaml; missing file or sections fall back to defaults."""
    data: dict = {}
    if path is not None:
        if path.is_file():
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            if loaded is not None and not isinstance(loaded, dict):
                raise ValueError(
                    f"{path}: top-level config must be a mapping, got {type(loaded).__name__}"
                )
            data = loaded or {}
        elif path.exists():
            # Exists but is unusable (a directory, permissions...) — a likely
            # operator mistake; the intentional missing-file fallback stays
            # silent, this one must not be.
            logger.warning("config %s is not a readable file; using defaults", path)

    def _section(name: str) -> dict:
        raw = data.get(name)
        if raw is not None and not isinstance(raw, dict):
            raise ValueError(
                f"{path}: config section '{name}' must be a mapping, got {type(raw).__name__}"
            )
        return raw or {}

    paths_raw = _section("paths")
    storage_raw = _section("storage")
    exec_raw = _section("execution")
    health_timeout_raw = exec_raw.get("health_timeout_s", 2.0)
    if isinstance(health_timeout_raw, bool):
        raise ValueError(
            f"execution.health_timeout_s must be a number, got {health_timeout_raw!r}"
        )
    health_timeout_s = _positive_float(exec_raw, "health_timeout_s", 2.0)
    docker_raw = exec_raw.get("docker")
    if docker_raw is not None and not isinstance(docker_raw, dict):
        raise ValueError("execution.docker must be a mapping")
    docker_raw = docker_raw or {}
    docker_network = _docker_network(docker_raw.get("network", "none"))
    conc_raw = _section("concurrency")
    retries_raw = _section("retries")
    budgets_raw = _section("budgets")
    critic_raw = _section("critic")

    storage_backend_raw = str(storage_raw.get("backend", "sqlite")).lower()
    if storage_backend_raw not in {"sqlite", "postgres"}:
        raise ValueError(
            "storage.backend must be 'sqlite' or 'postgres', "
            f"got {storage_backend_raw!r}"
        )
    postgres_dsn_raw = storage_raw.get("postgres_dsn")
    if postgres_dsn_raw is None or postgres_dsn_raw == "":
        postgres_dsn_raw = os.environ.get("CODEFURY_DATABASE_URL") or os.environ.get(
            "DATABASE_URL"
        )
    if postgres_dsn_raw is not None and not isinstance(postgres_dsn_raw, str):
        raise ValueError("storage.postgres_dsn must be a string")
    postgres_dsn = postgres_dsn_raw.strip() if postgres_dsn_raw else None
    if storage_backend_raw == "postgres" and not postgres_dsn:
        raise ValueError(
            "storage.backend is 'postgres' but no DSN was provided; set "
            "storage.postgres_dsn, CODEFURY_DATABASE_URL, or DATABASE_URL"
        )
    storage_backend = cast(StorageBackend, storage_backend_raw)
    runtime_kind = _runtime_kind(exec_raw.get("runtime", "process"))
    kubernetes_raw = exec_raw.get("kubernetes")
    if kubernetes_raw is not None and not isinstance(kubernetes_raw, dict):
        raise ValueError("execution.kubernetes must be a mapping")
    kubernetes_config = _kubernetes_config(
        kubernetes_raw or {}, runtime=runtime_kind
    )

    config = Config(
        storage=StorageConfig(
            backend=storage_backend,
            postgres_dsn=postgres_dsn,
        ),
        paths=PathsConfig(
            workspaces=Path(paths_raw.get("workspaces", PathsConfig.workspaces)),
            domains=Path(paths_raw.get("domains", PathsConfig.domains)),
            db=Path(paths_raw.get("db", PathsConfig.db)),
            execution_db=Path(paths_raw.get("execution_db", PathsConfig.execution_db)),
            assignment_db=Path(
                paths_raw.get("assignment_db", PathsConfig.assignment_db)
            ),
            logs=Path(paths_raw.get("logs", PathsConfig.logs)),
        ),
        execution=ExecutionConfig(
            executor=str(exec_raw.get("executor", "local")).lower(),
            remote_url=str(exec_raw.get("remote_url", "http://127.0.0.1:8765")),
            remote_token_env=str(
                exec_raw.get("remote_token_env", "CODEFURY_WORKER_TOKEN")
            ).strip(),
            remote_tls_ca_file=_optional_str(
                exec_raw, "remote_tls_ca_file", prefix="execution"
            ),
            nodes=_worker_nodes(exec_raw.get("nodes", [])),
            health_timeout_s=health_timeout_s,
            remote_request_timeout_s=_positive_float(
                exec_raw, "remote_request_timeout_s", 10.0
            ),
            remote_poll_interval_s=_positive_float(
                exec_raw, "remote_poll_interval_s", 0.25
            ),
            remote_recovery_deadline_s=_positive_float(
                exec_raw, "remote_recovery_deadline_s", 60.0
            ),
            remote_max_backoff_s=_positive_float(exec_raw, "remote_max_backoff_s", 5.0),
            runtime=runtime_kind,
            kubernetes=kubernetes_config,
            docker=DockerRuntimeConfig(
                image=str(docker_raw.get("image", "codefury-worker:dev")),
                cpu_limit=_positive_float(
                    docker_raw, "cpu_limit", 2.0, prefix="execution.docker"
                ),
                memory_limit_mb=_positive_int(
                    docker_raw, "memory_limit_mb", 1024, prefix="execution.docker"
                ),
                network=docker_network,
            ),
            harness=str(exec_raw.get("harness", DEFAULT_HARNESS)),
            worker_command=_worker_command(exec_raw),
            test_command=_as_list(exec_raw.get("test_command"))
            or list(DEFAULT_TEST_COMMAND),
            worker_timeout_s=_positive_float(
                exec_raw, "worker_timeout_s", DEFAULT_WORKER_TIMEOUT_S
            ),
        ),
        concurrency=ConcurrencyConfig(
            max_workers=int(conc_raw.get("max_workers", ConcurrencyConfig.max_workers)),
            global_slots=(
                _positive_int(conc_raw, "global_slots", 1, prefix="concurrency")
                if "global_slots" in conc_raw else None
            ),
            project_slots=(
                _positive_int(conc_raw, "project_slots", 1, prefix="concurrency")
                if "project_slots" in conc_raw else None
            ),
        ),
        retries=RetryConfig(
            max_worker_retries=int(
                retries_raw.get("max_worker_retries", RetryConfig.max_worker_retries)
            ),
            max_manager_escalations=int(
                retries_raw.get(
                    "max_manager_escalations", RetryConfig.max_manager_escalations
                )
            ),
            max_reconcile_attempts=int(
                retries_raw.get(
                    "max_reconcile_attempts", RetryConfig.max_reconcile_attempts
                )
            ),
        ),
        budgets=BudgetsConfig(
            worker_tokens=_token_cap(
                budgets_raw, "worker_tokens", BudgetsConfig.worker_tokens
            ),
            manager_tokens=_token_cap(
                budgets_raw, "manager_tokens", BudgetsConfig.manager_tokens
            ),
            domain_lead_tokens=_token_cap(
                budgets_raw, "domain_lead_tokens", BudgetsConfig.domain_lead_tokens
            ),
            architect_tokens=_token_cap(
                budgets_raw, "architect_tokens", BudgetsConfig.architect_tokens
            ),
        ),
        critic=CriticConfig(
            enabled=bool(critic_raw.get("enabled", CriticConfig.enabled)),
            strict=bool(critic_raw.get("strict", CriticConfig.strict)),
            max_changed_files=int(
                critic_raw.get("max_changed_files", CriticConfig.max_changed_files)
            ),
            forbidden_globs=[
                str(glob)
                for glob in critic_raw.get("forbidden_globs", DEFAULT_FORBIDDEN_GLOBS)
            ],
        ),
    )

    if not config.execution.docker.image or config.execution.docker.image.startswith(
        "-"
    ):
        raise ValueError("execution.docker.image must be a nonempty image reference")
    if config.execution.docker.memory_limit_mb < 6:
        raise ValueError("execution.docker.memory_limit_mb must be >= 6")

    if config.execution.executor not in {"local", "remote", "distributed"}:
        raise ValueError(
            "execution.executor must be 'local', 'remote', or 'distributed', "
            f"got {config.execution.executor!r}"
        )
    if config.execution.executor == "distributed" and not config.execution.nodes:
        raise ValueError(
            "execution.nodes must contain at least one node for distributed execution"
        )
    if config.execution.executor == "remote":
        validate_worker_endpoint(
            config.execution.remote_url, label="execution.remote_url"
        )
    slots = config.concurrency
    if slots.global_slots is not None or slots.project_slots is not None:
        if slots.global_slots is None or slots.project_slots is None:
            raise ValueError("set both concurrency.global_slots and concurrency.project_slots")
        if slots.project_slots > slots.global_slots:
            raise ValueError("concurrency.project_slots cannot exceed global_slots")
        if config.storage.backend != "postgres" or config.execution.executor != "distributed":
            raise ValueError("shared concurrency slots require distributed execution with postgres")
    if config.concurrency.max_workers < 1:
        raise ValueError(
            f"concurrency.max_workers must be >= 1, got {config.concurrency.max_workers}"
            " (0 would deadlock every worker dispatch)"
        )
    if config.retries.max_reconcile_attempts < 0:
        raise ValueError(
            "retries.max_reconcile_attempts must be >= 0, got "
            f"{config.retries.max_reconcile_attempts}"
        )
    if config.critic.max_changed_files < 1:
        raise ValueError(
            "critic.max_changed_files must be >= 1, got "
            f"{config.critic.max_changed_files} (every real change would be churn)"
        )
    env_cmd = _new_or_legacy(
        os.environ.get("WORKER_CMD"),
        os.environ.get("ZCODE_CMD"),
        "ZCODE_CMD is deprecated; rename it to WORKER_CMD",
    )
    if env_cmd:
        config.execution.worker_command = shlex.split(str(env_cmd))
    return config


def _new_or_legacy(new: object, old: object, deprecation: str) -> object:
    """Resolve a renamed setting: a non-empty new value wins; otherwise a
    non-empty legacy value is used with a deprecation warning. Empty new
    values carry no opinion, so the legacy setting still applies."""
    if new:
        return new
    if old:
        logger.warning(deprecation)
    return old


def _worker_command(exec_raw: dict) -> list[str]:
    """Resolve the worker command from the execution section (new
    ``worker_command`` key, legacy ``zcode_command`` key, or the default)."""
    raw = _new_or_legacy(
        exec_raw.get("worker_command"),
        exec_raw.get("zcode_command"),
        "execution.zcode_command is deprecated; rename it to worker_command",
    )
    return _as_list(raw) or list(DEFAULT_WORKER_COMMAND)
