"""Tests for orchestrator.config."""

from pathlib import Path

import pytest
from orchestrator.config import DEFAULT_TEST_COMMAND, load_config

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


@pytest.fixture(autouse=True)
def _no_worker_cmd_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep ambient WORKER_CMD/ZCODE_CMD (e.g. set for a demo run) out of
    file-loading tests."""
    monkeypatch.delenv("WORKER_CMD", raising=False)
    monkeypatch.delenv("ZCODE_CMD", raising=False)
    monkeypatch.delenv("CODEFURY_DATABASE_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)


def test_committed_config_parses() -> None:
    """Smoke-check only: the committed config.yaml is a tuned deployment
    artifact — its operational values must not be pinned here."""
    assert load_config(REPO_CONFIG).concurrency.max_workers == 3


def test_unknown_keys_are_ignored(tmp_path: Path) -> None:
    """Untuned/extra keys in config.yaml (deploy-time metadata, future knobs)
    must not break loading — the loader pins only the schema it knows."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "model_effort:\n  simple_task: low\nunknown_section:\n  a: 1\n",
        encoding="utf-8",
    )
    config = load_config(config_file)
    assert config.concurrency.max_workers == 3


def test_negative_max_managers_is_not_validated_away(tmp_path: Path) -> None:
    """max_managers was removed with the concurrency cap it once fed; until a
    consumer exists it is an inert key — loading must simply ignore it."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text("concurrency:\n  max_managers: -2\n", encoding="utf-8")
    assert load_config(config_file).concurrency.max_workers == 3


def test_explicit_values_load_from_fixture(tmp_path: Path) -> None:
    """Loader behavior verified against a dedicated fixture, decoupled from
    the repo's tunable config.yaml."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "execution:\n"
        "  worker_command: [/usr/bin/python3, agent.py]\n"
        "  worker_timeout_s: 60\n"
        "paths:\n"
        "  db: ./custom.db\n"
        "  execution_db: ./worker-executions.db\n"
        "  assignment_db: ./worker-assignments.db\n"
        "  workspaces: ./ws\n"
        "retries:\n"
        "  max_worker_retries: 1\n",
        encoding="utf-8",
    )
    config = load_config(config_file)
    assert config.execution.worker_command == ["/usr/bin/python3", "agent.py"]
    assert config.execution.worker_timeout_s == 60.0
    assert config.paths.db == Path("./custom.db")
    assert config.paths.execution_db == Path("./worker-executions.db")
    assert config.paths.assignment_db == Path("./worker-assignments.db")
    assert config.paths.workspaces == Path("./ws")
    assert config.retries.max_worker_retries == 1


def test_missing_file_falls_back_to_defaults() -> None:
    config = load_config(Path("does-not-exist.yaml"))
    assert config.execution.worker_command == ["zcode"]
    assert config.execution.harness == "cli"
    assert config.execution.test_command == DEFAULT_TEST_COMMAND
    assert config.paths.db == Path("./data/orchestrator.db")
    assert config.paths.execution_db == Path("./data/worker-executions.db")
    assert config.paths.assignment_db == Path("./data/worker-assignments.db")
    assert config.storage.backend == "sqlite"
    assert config.storage.postgres_dsn is None
    assert config.paths.logs == Path("./logs")
    assert config.budgets.worker_tokens == 50000
    assert config.budgets.manager_tokens == 150000
    assert config.budgets.domain_lead_tokens == 300000
    assert config.budgets.architect_tokens == 500000


def test_postgres_storage_uses_configured_connection_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CODEFURY_DATABASE_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "storage:\n  backend: postgres\n  postgres_dsn: 'postgresql://db/app'\n",
        encoding="utf-8",
    )
    config = load_config(config_file)
    assert config.storage.backend == "postgres"
    assert config.storage.postgres_dsn == "postgresql://db/app"


def test_postgres_storage_reads_connection_url_from_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEFURY_DATABASE_URL", "postgresql://env/db")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    config_file = tmp_path / "config.yaml"
    config_file.write_text("storage:\n  backend: postgres\n", encoding="utf-8")
    config = load_config(config_file)
    assert config.storage.postgres_dsn == "postgresql://env/db"


def test_postgres_storage_requires_connection_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CODEFURY_DATABASE_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    config_file = tmp_path / "config.yaml"
    config_file.write_text("storage:\n  backend: postgres\n", encoding="utf-8")
    with pytest.raises(ValueError, match="CODEFURY_DATABASE_URL"):
        load_config(config_file)


def test_budgets_load_from_yaml(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "budgets:\n"
        "  worker_tokens: 100\n"
        "  manager_tokens: 200\n"
        "  domain_lead_tokens: 300\n"
        "  architect_tokens: 400\n",
        encoding="utf-8",
    )
    budgets = load_config(config_file).budgets
    assert budgets.worker_tokens == 100
    assert budgets.manager_tokens == 200
    assert budgets.domain_lead_tokens == 300
    assert budgets.architect_tokens == 400


def test_null_budget_disables_cap(tmp_path: Path) -> None:
    """An explicit null means 'no cap' — distinct from a missing key, which
    falls back to the tuned default (a surprise cap on fresh checkouts)."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text("budgets:\n  worker_tokens: null\n", encoding="utf-8")
    budgets = load_config(config_file).budgets
    assert budgets.worker_tokens is None
    assert budgets.manager_tokens == 150000


def test_negative_budget_rejected(tmp_path: Path) -> None:
    """A negative cap would block every dispatch instantly while looking like
    a tuned value — reject it at load time with the key named."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text("budgets:\n  manager_tokens: -1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="manager_tokens"):
        load_config(config_file)


def test_non_numeric_budget_rejected(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("budgets:\n  worker_tokens: lots\n", encoding="utf-8")
    with pytest.raises(ValueError, match="worker_tokens"):
        load_config(config_file)


def test_logs_path_override(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("paths:\n  logs: ./var/runlog\n", encoding="utf-8")
    assert load_config(config_file).paths.logs == Path("./var/runlog")


def test_custom_yaml_sections(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "execution:\n"
        "  worker_command: [/usr/bin/python3, agent.py]\n"
        "  worker_timeout_s: 60\n"
        "paths:\n"
        "  db: ./custom.db\n",
        encoding="utf-8",
    )
    config = load_config(config_file)
    assert config.execution.worker_command == ["/usr/bin/python3", "agent.py"]
    assert config.execution.worker_timeout_s == 60.0
    assert config.paths.db == Path("./custom.db")


def test_env_var_overrides_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WORKER_CMD", "python3 scripts/fake_worker.py")
    config = load_config(tmp_path / "missing.yaml")
    assert config.execution.worker_command == ["python3", "scripts/fake_worker.py"]


def test_legacy_zcode_cmd_env_still_overrides_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-Phase-9 environments export ZCODE_CMD; it must keep working."""
    monkeypatch.setenv("ZCODE_CMD", "python3 scripts/fake_worker.py")
    config = load_config(tmp_path / "missing.yaml")
    assert config.execution.worker_command == ["python3", "scripts/fake_worker.py"]


def test_worker_cmd_wins_over_legacy_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZCODE_CMD", "legacy-agent")
    monkeypatch.setenv("WORKER_CMD", "new-agent")
    config = load_config(tmp_path / "missing.yaml")
    assert config.execution.worker_command == ["new-agent"]


def test_env_var_overrides_command_keeps_quoted_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Quoted arguments (spaces inside a single argv token) must survive —
    plain str.split() would silently mangle them into wrong argv entries."""
    monkeypatch.setenv(
        "WORKER_CMD", '"/usr/local/my agent/bin/agent" --flag "slow tests"'
    )
    config = load_config(tmp_path / "missing.yaml")
    assert config.execution.worker_command == [
        "/usr/local/my agent/bin/agent",
        "--flag",
        "slow tests",
    ]


def test_legacy_zcode_command_key_still_loads(tmp_path: Path) -> None:
    """Pre-Phase-9 config.yaml files name the key zcode_command; the loader
    accepts it as a fallback so existing deployments keep working."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "execution:\n  zcode_command: [/usr/bin/python3, agent.py]\n",
        encoding="utf-8",
    )
    config = load_config(config_file)
    assert config.execution.worker_command == ["/usr/bin/python3", "agent.py"]


def test_worker_command_key_wins_over_legacy_key(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "execution:\n"
        "  zcode_command: [legacy, agent]\n"
        "  worker_command: [current, agent]\n",
        encoding="utf-8",
    )
    config = load_config(config_file)
    assert config.execution.worker_command == ["current", "agent"]


def test_empty_worker_command_falls_back_to_legacy_key(tmp_path: Path) -> None:
    """An explicit empty worker_command carries no opinion; a present legacy
    key must still be honored rather than silently dropping to the default."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "execution:\n  zcode_command: [legacy, agent]\n  worker_command: []\n",
        encoding="utf-8",
    )
    config = load_config(config_file)
    assert config.execution.worker_command == ["legacy", "agent"]


def test_critic_section_defaults_when_missing() -> None:
    config = load_config(Path("does-not-exist.yaml"))
    assert config.critic.enabled is True
    assert config.critic.strict is False
    assert config.critic.max_changed_files == 20
    assert config.critic.forbidden_globs, "sane forbidden-path defaults must exist"


def test_critic_section_loads_overrides(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "critic:\n"
        "  enabled: true\n"
        "  strict: true\n"
        "  max_changed_files: 5\n"
        "  forbidden_globs: ['.env*', '*.pem']\n",
        encoding="utf-8",
    )
    critic = load_config(config_file).critic
    assert critic.enabled is True
    assert critic.strict is True
    assert critic.max_changed_files == 5
    assert critic.forbidden_globs == [".env*", "*.pem"]


def test_critic_can_be_disabled(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("critic:\n  enabled: false\n", encoding="utf-8")
    assert load_config(config_file).critic.enabled is False


def test_critic_invalid_max_changed_files_rejected(tmp_path: Path) -> None:
    """A cap below 1 would flag every real change as churn — reject at load."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text("critic:\n  max_changed_files: 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="max_changed_files"):
        load_config(config_file)


def test_harness_selects_backend(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("execution:\n  harness: cli\n", encoding="utf-8")
    assert load_config(config_file).execution.harness == "cli"


def test_execution_adapter_defaults_to_local_and_loads_remote(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "execution:\n"
        "  executor: remote\n"
        "  remote_url: http://127.0.0.1:9000\n"
        "  remote_request_timeout_s: 3\n"
        "  remote_poll_interval_s: 0.1\n"
        "  remote_recovery_deadline_s: 12\n"
        "  remote_max_backoff_s: 2\n",
        encoding="utf-8",
    )
    remote = load_config(config_file).execution
    assert remote.executor == "remote"
    assert remote.remote_url == "http://127.0.0.1:9000"
    assert remote.remote_request_timeout_s == 3.0
    assert remote.remote_poll_interval_s == 0.1
    assert remote.remote_recovery_deadline_s == 12.0
    assert remote.remote_max_backoff_s == 2.0
    assert load_config(Path("does-not-exist.yaml")).execution.executor == "local"


def test_unknown_execution_adapter_rejected(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("execution:\n  executor: cloud\n", encoding="utf-8")
    with pytest.raises(ValueError, match="execution.executor"):
        load_config(config_file)


def test_non_positive_remote_timeout_rejected(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "execution:\n  remote_request_timeout_s: 0\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="remote_request_timeout_s"):
        load_config(config_file)


def test_quoted_yaml_scalar_command_parsed_with_shlex(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "execution:\n  worker_command: 'run-agent --name \"my agent\"'\n",
        encoding="utf-8",
    )
    config = load_config(config_file)
    assert config.execution.worker_command == ["run-agent", "--name", "my agent"]


def test_existing_but_unusable_config_path_warns(tmp_path: Path, caplog) -> None:
    """A directory (or unreadable file) at an explicit path is a likely
    operator mistake — surface a warning instead of silently defaulting."""
    import logging

    directory = tmp_path / "config.yaml"
    directory.mkdir()
    with caplog.at_level(logging.WARNING, logger="orchestrator.config"):
        config = load_config(directory)
    assert config.execution.worker_command  # defaults still apply
    assert any("not a readable file" in record.message for record in caplog.records)


def test_missing_config_path_stays_silent(tmp_path: Path, caplog) -> None:
    """Missing-file fallback is intentional (fresh checkouts); no warning."""
    import logging

    with caplog.at_level(logging.WARNING, logger="orchestrator.config"):
        load_config(tmp_path / "does-not-exist.yaml")
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_non_positive_max_workers_rejected(tmp_path: Path) -> None:
    """max_workers: 0 would deadlock every dispatch (Semaphore(0) is never
    acquirable) — invalid configuration must fail fast at load time."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text("concurrency:\n  max_workers: 0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(config_file)


def test_default_reconcile_attempts_is_one() -> None:
    config = load_config(Path("does-not-exist.yaml"))
    assert config.retries.max_reconcile_attempts == 1


def test_custom_yaml_overrides_reconcile_attempts(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("retries:\n  max_reconcile_attempts: 2\n", encoding="utf-8")
    config = load_config(config_file)
    assert config.retries.max_reconcile_attempts == 2


def test_negative_reconcile_attempts_rejected(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("retries:\n  max_reconcile_attempts: -1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(config_file)


@pytest.mark.parametrize("bad", ["0", "-5", ".nan", ".inf"])
def test_non_positive_worker_timeout_rejected(tmp_path: Path, bad: str) -> None:
    """A non-positive timeout would make every worker time out immediately —
    reject it at load time with the offending key named."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(f"execution:\n  worker_timeout_s: {bad}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="worker_timeout_s"):
        load_config(config_file)


def test_valid_worker_timeout_accepted(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("execution:\n  worker_timeout_s: 90\n", encoding="utf-8")
    assert load_config(config_file).execution.worker_timeout_s == 90.0


def test_non_mapping_top_level_rejected(tmp_path: Path) -> None:
    """A scalar/list yaml root must fail with an actionable message, not an
    AttributeError from deep inside the loader."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text("- item\n- another\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(config_file)


@pytest.mark.parametrize(
    "section", ["paths", "storage", "execution", "concurrency", "retries"]
)
def test_non_mapping_section_rejected(tmp_path: Path, section: str) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(f"{section}: just-a-string\n", encoding="utf-8")
    with pytest.raises(ValueError, match=section):
        load_config(config_file)


def test_unknown_storage_backend_is_rejected(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("storage:\n  backend: mysql\n", encoding="utf-8")
    with pytest.raises(ValueError, match="storage.backend"):
        load_config(config_file)


def test_docker_runtime_config_loads_and_process_remains_default(
    tmp_path: Path,
) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "execution:\n"
        "  runtime: docker\n"
        "  docker:\n"
        "    image: codefury-worker:test\n"
        "    cpu_limit: 1.5\n"
        "    memory_limit_mb: 768\n"
        "    network: none\n",
        encoding="utf-8",
    )
    config = load_config(config_file)
    assert config.execution.runtime == "docker"
    assert config.execution.docker.image == "codefury-worker:test"
    assert config.execution.docker.cpu_limit == 1.5
    assert config.execution.docker.memory_limit_mb == 768
    assert config.execution.docker.network == "none"
    assert load_config(Path("does-not-exist.yaml")).execution.runtime == "process"


@pytest.mark.parametrize(
    ("config_text", "message"),
    [
        ("runtime: containerd", "execution.runtime"),
        ("docker:\n    cpu_limit: 0", "cpu_limit"),
        ("docker:\n    memory_limit_mb: 4", "memory_limit_mb"),
        ("docker:\n    memory_limit_mb: 1024.5", "memory_limit_mb"),
        ("docker:\n    network: bad network", "network"),
        ("docker:\n    network: host", "network"),
        ("docker: []", "execution.docker"),
    ],
)
def test_invalid_runtime_configuration_is_rejected(
    tmp_path: Path, config_text: str, message: str
) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "execution:\n  " + config_text.replace("\n", "\n  ") + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=message):
        load_config(config_file)


def test_distributed_execution_loads_static_nodes_and_health_timeout(
    tmp_path: Path,
) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "execution:\n"
        "  executor: distributed\n"
        "  health_timeout_s: 1.5\n"
        "  nodes:\n"
        "    - id: worker-a\n"
        "      url: http://127.0.0.1:8765\n"
        "    - id: worker-b\n"
        "      url: http://[::1]:8766/\n"
        "    - id: worker-c\n"
        "      url: http://localhost:8767\n",
        encoding="utf-8",
    )

    execution = load_config(config_file).execution
    assert execution.executor == "distributed"
    assert execution.health_timeout_s == 1.5
    assert [(node.node_id, node.base_url) for node in execution.nodes] == [
        ("worker-a", "http://127.0.0.1:8765"),
        ("worker-b", "http://[::1]:8766"),
        ("worker-c", "http://localhost:8767"),
    ]


def test_distributed_execution_requires_at_least_one_node(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("execution:\n  executor: distributed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="execution.nodes.*at least one"):
        load_config(config_file)


@pytest.mark.parametrize("timeout", [0, -1, "nan", "inf", True])
def test_node_health_timeout_must_be_positive_finite(
    tmp_path: Path, timeout: object
) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        f"execution:\n  health_timeout_s: {timeout}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="health_timeout_s"):
        load_config(config_file)


@pytest.mark.parametrize(
    ("nodes_yaml", "message"),
    [
        ("nodes: {}", "execution.nodes must be a list"),
        ("nodes:\n    - url: http://127.0.0.1:8000", r"\.id"),
        (
            "nodes:\n    - id: ' '\n      url: http://127.0.0.1:8000",
            r"\.id",
        ),
        (
            "nodes:\n    - id: worker-a\n      url: http://127.0.0.1:8000\n"
            "    - id: worker-a\n      url: http://127.0.0.1:8001",
            "duplicate node ID",
        ),
        (
            "nodes:\n    - id: worker-a\n      url: http://localhost:8000\n"
            "    - id: worker-b\n      url: http://127.0.0.1:8000/",
            "duplicate endpoint",
        ),
    ],
)
def test_invalid_node_configuration_is_rejected(
    tmp_path: Path, nodes_yaml: str, message: str
) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "execution:\n  executor: distributed\n  "
        + nodes_yaml.replace("\n", "\n  ")
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=message):
        load_config(config_file)


@pytest.mark.parametrize(
    "url",
    [
        # ANC-24: HTTPS is accepted for any host (loopback included); plain
        # HTTP stays loopback-only, and origin-only shape is still required.
        "http://example.com:8765",
        "http://192.168.1.10:8765",
        "http://127.0.0.2:8765",
        "http://localhost.evil:8765",
        "http://user@127.0.0.1:8765",
        "http://127.0.0.1:8765/prefix",
        "https://user@127.0.0.1:8765",
        "https://127.0.0.1:8765/prefix",
    ],
)
def test_worker_node_urls_must_be_secure_origins(
    tmp_path: Path, url: str
) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        f"execution:\n  nodes:\n    - id: worker-a\n      url: {url}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="execution.nodes URL"):
        load_config(config_file)


def test_https_worker_node_loads_with_token_env_and_ca(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "execution:\n"
        "  executor: distributed\n"
        "  nodes:\n"
        "    - id: worker-remote\n"
        "      url: https://worker.internal:8765\n"
        "      token_env: WORKER_REMOTE_TOKEN\n"
        "      tls_ca_file: /etc/codefury/ca.pem\n",
        encoding="utf-8",
    )
    config = load_config(config_file)
    node = config.execution.nodes[0]
    assert node.base_url == "https://worker.internal:8765"
    assert node.auth_token_env == "WORKER_REMOTE_TOKEN"
    assert node.tls_ca_file == "/etc/codefury/ca.pem"


def test_https_remote_url_loads_with_token_env(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "execution:\n"
        "  executor: remote\n"
        "  remote_url: https://worker.internal:8765\n"
        "  remote_token_env: WORKER_REMOTE_TOKEN\n"
        "  remote_tls_ca_file: /etc/codefury/ca.pem\n",
        encoding="utf-8",
    )
    config = load_config(config_file)
    assert config.execution.remote_token_env == "WORKER_REMOTE_TOKEN"
    assert config.execution.remote_tls_ca_file == "/etc/codefury/ca.pem"


def test_plain_http_remote_url_is_rejected(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "execution:\n"
        "  executor: remote\n"
        "  remote_url: http://worker.internal:8765\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="execution.remote_url"):
        load_config(config_file)


def test_require_runtime_class_needs_a_named_class(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "execution:\n"
        "  kubernetes:\n"
        "    require_runtime_class: true\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="require_runtime_class"):
        load_config(config_file)

    config_file.write_text(
        "execution:\n"
        "  kubernetes:\n"
        "    runtime_class: gvisor\n"
        "    require_runtime_class: true\n",
        encoding="utf-8",
    )
    config = load_config(config_file)
    assert config.execution.kubernetes.runtime_class == "gvisor"
    assert config.execution.kubernetes.require_runtime_class is True
