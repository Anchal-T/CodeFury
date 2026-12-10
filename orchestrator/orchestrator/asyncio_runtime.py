"""Small helpers for starting async graph entry points portably."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Coroutine
from typing import Any, TypeVar

T = TypeVar("T")


def run_async(
    coroutine: Coroutine[Any, Any, T], *, selector_loop: bool = False
) -> T:
    """Run a coroutine, selecting a Windows loop when async psycopg needs it.

    The orchestrator launches worker commands with synchronous subprocess APIs
    inside ``asyncio.to_thread``. That keeps subprocess execution available
    while the PostgreSQL checkpointer uses Windows' selector event loop.
    """
    if selector_loop and sys.platform == "win32":
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            return runner.run(coroutine)
    return asyncio.run(coroutine)
