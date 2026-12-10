"""Connection lifecycle for the PostgreSQL LangGraph checkpointer."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

_CHECKPOINT_MIGRATION_LOCK_KEY = 0x434F444546554C47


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
        from psycopg import AsyncConnection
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
        # LangGraph's own migration table has no cross-process lock. Poll with
        # try-lock in autocommit mode: a blocked advisory-lock query would keep
        # a virtual transaction open, which can deadlock a concurrent index build.
        async with await AsyncConnection.connect(
            dsn,
            autocommit=True,
        ) as migration_lock:
            while True:
                result = await migration_lock.execute(
                    "SELECT pg_try_advisory_lock(%s)",
                    (_CHECKPOINT_MIGRATION_LOCK_KEY,),
                )
                if (await result.fetchone())[0]:
                    break
                await asyncio.sleep(0.1)
            await checkpointer.setup()
        yield checkpointer
