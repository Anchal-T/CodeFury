"""Windows-compatible async entry point selection."""

from __future__ import annotations

import asyncio

from orchestrator import asyncio_runtime


def test_windows_postgres_entry_point_uses_selector_loop(monkeypatch) -> None:
    monkeypatch.setattr(asyncio_runtime.sys, "platform", "win32")

    async def active_loop_type() -> type[asyncio.AbstractEventLoop]:
        return type(asyncio.get_running_loop())

    loop_type = asyncio_runtime.run_async(active_loop_type(), selector_loop=True)
    assert issubclass(loop_type, asyncio.SelectorEventLoop)
