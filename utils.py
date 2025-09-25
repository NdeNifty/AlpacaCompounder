"""
Utilities for logging and throttling.
"""
import asyncio
from functools import wraps
from typing import Callable
from loguru import logger as loguru_logger


def setup_logging(level: str, log_file: str) -> None:
    """Configure logging."""
    loguru_logger.add(log_file, rotation="1 MB", level=level.upper())
    loguru_logger.level("TRACE", color="<white>")


def throttle(rate: int, period: int):
    """Decorator factory for rate limiting."""
    def decorator(fn: Callable) -> Callable:
        sem = asyncio.Semaphore(rate)  # Initialize semaphore here
        last_reset = asyncio.get_event_loop().time()

        @wraps(fn)
        async def throttled(*args, **kwargs):
            nonlocal last_reset, sem
            async with sem:
                now = asyncio.get_event_loop().time()
                if now - last_reset > period:
                    last_reset = now
                    sem = asyncio.Semaphore(rate)  # Reset semaphore
                return await fn(*args, **kwargs)
        return throttled
    return decorator