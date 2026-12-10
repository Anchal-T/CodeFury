"""Connection lifecycle for the PostgreSQL LangGraph checkpointer."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager


@asynccontextmanager
async def open_postgres_checkpointer(
    dsn: str,
) -> AsyncIterator[object]:
    """Open, initialize, and close an async PostgreSQL checkpointer.

    The PostgreSQL saver package remains an optional backend dependency. Importing
    this module therefore does not make the local SQLite backend depend on it.
    """
    try:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        from psycopg_pool import AsyncConnectionPool
    except ImportError as exc:
        raise RuntimeError(
            "PostgreSQL checkpoints require langgraph-checkpoint-postgres"
        ) from exc

    async with AsyncConnectionPool(
        dsn,
        kwargs={"autocommit": True},
    ) as pool:
        checkpointer = AsyncPostgresSaver(pool)
        await checkpointer.setup()
        yield checkpointer
