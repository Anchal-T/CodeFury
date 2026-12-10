"""Opt-in integration coverage for PostgreSQL LangGraph checkpoints."""

from __future__ import annotations

import asyncio
import os
import typing
from uuid import uuid4

import pytest

from orchestrator.memory.postgres_checkpointer import open_postgres_checkpointer


class _CheckpointState(typing.TypedDict):
    value: str


def test_postgres_checkpoint_survives_reopen_with_stable_thread_id() -> None:
    dsn = os.environ.get("TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("TEST_POSTGRES_DSN is not configured")
    pytest.importorskip("langgraph.checkpoint.postgres")
    pytest.importorskip("psycopg_pool")

    from langgraph.constants import END, START
    from langgraph.graph import StateGraph

    thread_id = f"anc8-test:{uuid4().hex}"
    config = {"configurable": {"thread_id": thread_id}}
    builder = StateGraph(_CheckpointState)
    builder.add_node("save", lambda _state: {"value": "persisted"})
    builder.add_edge(START, "save")
    builder.add_edge("save", END)
    graph = builder.compile

    async def verify_restart() -> None:
        try:
            async with open_postgres_checkpointer(dsn) as checkpointer:
                await graph(checkpointer=checkpointer).ainvoke(
                    {"value": "initial"}, config=config
                )

            async with open_postgres_checkpointer(dsn) as checkpointer:
                saved = await checkpointer.aget_tuple(config)
                assert saved is not None
                assert saved.config["configurable"]["thread_id"] == thread_id
                assert saved.checkpoint["channel_values"]["value"] == "persisted"
        finally:
            async with open_postgres_checkpointer(dsn) as checkpointer:
                await checkpointer.adelete_thread(thread_id)

    asyncio.run(verify_restart())
