"""Build and inspect a shared, pinned repository snapshot from the coordinator."""

from __future__ import annotations

import json
import os
from pathlib import Path

import click

from orchestrator.config import load_config
from orchestrator.execution.worktree_manager import find_repo_root
from orchestrator.memory.repository_index import RepositoryIndex
from orchestrator.memory.store_factory import require_postgres_dsn
from orchestrator.memory.vector import FastEmbedder


@click.command("repo-index")
@click.option("--tenant", required=True, help="Trusted coordinator tenant ID.")
@click.option("--revision", required=True, help="Full Git commit SHA; no mutable refs.")
@click.option("--config", default="config.yaml", type=click.Path(path_type=Path))
@click.option("--semantic", is_flag=True, help="Use a separate local MiniLM index.")
@click.option("--query", help="Search an existing snapshot instead of building it.")
@click.option("--references-to", help="Look up an exact reference or import instead.")
@click.option("--limit", type=click.IntRange(1, 100), default=5, show_default=True)
def index_command(tenant, revision, config, semantic, query, references_to, limit):
    """Build a PostgreSQL index or query it at the exact same scope and commit."""
    if query is not None and references_to is not None:
        raise click.UsageError("choose either --query or --references-to")
    if semantic and os.environ.get("ORCHESTRATOR_SEMANTIC") == "0":
        raise click.UsageError("semantic indexing disabled by ORCHESTRATOR_SEMANTIC=0")
    try:
        settings = load_config(config)
        if settings.storage.backend != "postgres":
            raise click.UsageError("repo-index requires storage.backend: postgres")
        index = RepositoryIndex(
            require_postgres_dsn(settings.storage),
            tenant=tenant,
            repo=find_repo_root(Path.cwd()),
            forbidden=tuple(settings.critic.forbidden_globs),
            model=FastEmbedder() if semantic else None,
            model_id=FastEmbedder.DEFAULT_MODEL_NAME if semantic else None,
        )
        if query is None and references_to is None:
            result = index.build(revision)
        else:
            result = index.search(
                revision,
                query if query is not None else references_to,
                references=references_to is not None,
                limit=limit,
            )
    except (LookupError, RuntimeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(result))
