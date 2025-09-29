"""
Utilities for logging, throttling, and metrics calculation.
"""
import asyncio
from functools import wraps
from typing import Callable, Dict
from loguru import logger as loguru_logger
import pandas as pd
import numpy as np


def setup_logging(level: str, log_file: str) -> None:
    """Configure logging."""
    loguru_logger.add(log_file, rotation="1 MB", level=level.upper())
    loguru_logger.level("TRACE", color="<white>")


def throttle(rate: int, period: int):
    """Decorator factory for rate limiting."""
    def decorator(fn: Callable) -> Callable:
        sem = asyncio.Semaphore(rate)
        last_reset = asyncio.get_event_loop().time()

        @wraps(fn)
        async def throttled(*args, **kwargs):
            nonlocal last_reset, sem
            async with sem:
                now = asyncio.get_event_loop().time()
                if now - last_reset > period:
                    last_reset = now
                    sem = asyncio.Semaphore(rate)
                return await fn(*args, **kwargs)
        return throttled
    return decorator


def calculate_performance_metrics(results: Dict, portfolio_ts: pd.Series) -> Dict:
    """
    Calculate backtest performance metrics.

    Args:
        results (Dict): Backtest results.
        portfolio_ts (pd.Series): Time series of portfolio values.

    Returns:
        Dict: Dictionary of metrics.
    """
    metrics = {}
    trades = results["trades"]
    if not trades:
        return metrics

    # Win rate
    pnls = []
    for i in range(0, len(trades), 2):
        if i + 1 < len(trades) and trades[i]["action"] == "buy" and trades[i+1]["action"] == "sell":
            pnl = (trades[i+1]["price"] - trades[i]["price"]) * trades[i]["size"]
            pnls.append(pnl)
    if pnls:
        metrics["win_rate"] = sum(p > 0 for p in pnls) / len(pnls)

    # Average daily return (approximate)
    if not portfolio_ts.empty:
        daily_port = portfolio_ts.resample("D").last().dropna()
        returns = daily_port.pct_change().dropna()
        metrics["avg_daily_return"] = returns.mean()

        # Sharpe ratio (rf=0)
        metrics["sharpe_ratio"] = returns.mean() / returns.std() * np.sqrt(252) if returns.std() != 0 else 0

        # Max drawdown
        peak = daily_port.cummax()
        drawdown = (daily_port - peak) / peak
        metrics["max_drawdown"] = drawdown.min()

    return metrics