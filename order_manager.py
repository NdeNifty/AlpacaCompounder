"""
Order management module for simulating and executing trades via Alpaca API.
"""
from typing import Dict, Optional
from loguru import logger
import os
import numpy as np


class OrderManager:
    """
    Manages trade execution and simulation for the trading bot.

    Args:
        config (Dict): Configuration dictionary with trading settings.
    """
    def __init__(self, config: Dict):
        self.config = config
        self.api_key = os.getenv("ALPACA_API_KEY")
        self.api_secret = os.getenv("ALPACA_API_SECRET")
        self.mode = config.get("mode", "backtest")
        self.stop_loss_pct = config.get("stop_loss_pct", 0.05)
        self.take_profit_pct = config.get("take_profit_pct", 0.10)
        logger.info(f"OrderManager initialized with mode={self.mode}")

    def simulate_order(self, ticker: str, signal: int, price: float, position_size: float) -> Optional[Dict]:
        """
        Simulate a trade for backtesting.

        Args:
            ticker (str): Ticker symbol.
            signal (int): 1 (buy), -1 (sell), 0 (hold).
            price (float): Entry price.
            position_size (float): Number of shares.

        Returns:
            Optional[Dict]: Trade details (ticker, signal, price, shares, pnl) or None if invalid.
        """
        try:
            if signal not in [1, -1]:
                logger.debug(f"Invalid signal for {ticker}: {signal}")
                return None

            # Simulate trade execution
            shares = position_size / price if price > 0 else 0
            if shares <= 0:
                logger.warning(f"Invalid position size for {ticker}: {shares}")
                return None

            # Simulate PnL (simplified: assume exit at stop-loss or take-profit)
            if signal == 1:  # Buy
                exit_price = price * (1 + self.take_profit_pct) if np.random.rand() > 0.5 else price * (1 - self.stop_loss_pct)
            else:  # Sell
                exit_price = price * (1 - self.take_profit_pct) if np.random.rand() > 0.5 else price * (1 + self.stop_loss_pct)
            pnl = (exit_price - price) * shares * signal

            trade = {
                "ticker": ticker,
                "signal": "buy" if signal == 1 else "sell",
                "price": price,
                "shares": shares,
                "pnl": pnl
            }
            logger.debug(f"Simulated trade: {trade}")
            return trade
        except Exception as e:
            logger.error(f"Error simulating order for {ticker}: {e}")
            return None