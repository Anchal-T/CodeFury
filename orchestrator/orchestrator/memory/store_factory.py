"""Construct the configured shared-state backend for a CLI invocation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from orchestrator.config_models import StorageConfig

if TYPE_CHECKING:
    from orchestrator.config_models import Config
    from orchestrator.memory.postgres_store import PostgresStateStore
    from orchestrator.memory.store import StateStore


def require_postgres_dsn(storage: StorageConfig) -> str:
    """Return the configured PostgreSQL DSN or explain the missing setting."""
    if not storage.postgres_dsn:
        raise ValueError(
            "PostgreSQL storage requires storage.postgres_dsn or "
            "CODEFURY_DATABASE_URL or DATABASE_URL"
        )
    return storage.postgres_dsn


def create_state_store(
    config: Config, config_base: Path
) -> "StateStore | PostgresStateStore":
    """Build a local SQLite store or the configured shared PostgreSQL store."""
    scoped = "CODEFURY_CONTEXT_POLICY" in os.environ
    if scoped and config.storage.backend != "postgres":
        raise ValueError("scoped context requires PostgreSQL")
    if config.storage.backend == "sqlite":
        from orchestrator.memory.store import StateStore

        return StateStore(config_base / config.paths.db)
    if config.storage.backend == "postgres":
        from orchestrator.memory.postgres_store import PostgresStateStore

        store = PostgresStateStore(require_postgres_dsn(config.storage))
        if scoped:
            from orchestrator.memory.role_context import load_context

            store.role_context = load_context(
                store.dsn, tuple(config.critic.forbidden_globs),
                domains_dir=(config_base / config.paths.domains).resolve(),
            )
        return store
    raise ValueError(f"unknown storage backend {config.storage.backend!r}")
