"""Async utilities for running coroutines in Streamlit."""

import asyncio


def run_async(coro):
    """Run an async coroutine safely, even when an event loop is already running."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import nest_asyncio
        nest_asyncio.apply()
        return loop.run_until_complete(coro)

    return asyncio.run(coro)
