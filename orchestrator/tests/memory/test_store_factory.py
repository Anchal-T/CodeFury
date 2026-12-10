"""Backend selection for the shared state store."""

from pathlib import Path

import pytest

from orchestrator.config_models import Config, StorageConfig
from orchestrator.memory.postgres_store import PostgresStateStore
from orchestrator.memory.store import StateStore
from orchestrator.memory.store_factory import create_state_store


def test_create_state_store_keeps_sqlite_as_local_backend(tmp_path: Path) -> None:
    config = Config()
    with create_state_store(config, tmp_path) as store:
        assert isinstance(store, StateStore)
        assert store.db_path == tmp_path / config.paths.db
        store.init_schema()


def test_create_state_store_requires_postgres_dsn(tmp_path: Path) -> None:
    config = Config(storage=StorageConfig(backend="postgres"))
    with pytest.raises(ValueError, match="PostgreSQL storage requires"):
        create_state_store(config, tmp_path)


def test_create_state_store_selects_postgres_backend(tmp_path: Path) -> None:
    config = Config(
        storage=StorageConfig(backend="postgres", postgres_dsn="postgresql://db/app")
    )
    store = create_state_store(config, tmp_path)
    try:
        assert isinstance(store, PostgresStateStore)
    finally:
        store.close()
