"""
Manages order execution and simulation for the trading bot.
"""
from typing import Dict, Optional
import os
import numpy as np
from loguru import logger
from dotenv import load_dotenv
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

class OrderManager:
    """
    Manages order execution and simulation for the trading bot.

    Args:
        config (Dict): Configuration dictionary with trading settings.
    """
    def __init__(self, config: Dict):
        self.config = config
        load_dotenv()
        self.api_key = os.getenv("ALPACA_API_KEY")
        self.api_secret = os.getenv("ALPACA_API_SECRET")
        self.mode = config.get("mode", "backtest")
        self.stop_loss_pct = config.get("stop_loss_pct", 0.05)
        self.take_profit_pct = config.get("take_profit_pct", 0.10)
        self.commission_per_share = config.get("commission_per_share", 0.005)
        self.use_bracket_orders = config.get("use_bracket_orders", True)
        self.long_only = config.get("long_only", True)
        logger.info(f"OrderManager initialized with mode={self.mode}, long_only={self.long_only}")

    def simulate_order(self, ticker: str, signal: int, price: float, position_size: float) -> Optional[Dict]:
        """
        Simulate a trade for backtesting.

        Args:
            ticker (str): Ticker symbol.
            signal (int): 1 (buy), -1 (sell), 0 (hold).
            price (float): Entry price.
            position_size (float): Number of shares.

        Returns:
            Optional[Dict]: Trade details (ticker, action, price, shares, pnl) or None if invalid.
        """
        try:
            if signal not in [1, -1]:
                logger.debug(f"Invalid signal for {ticker}: {signal}")
                return None

            if self.long_only and signal == -1:
                logger.debug(f"Skipping sell signal for {ticker} in long-only mode")
                return None

            shares = position_size / price if price > 0 else 0
            if shares <= 0:
                logger.warning(f"Invalid position size for {ticker}: {shares}")
                return None

            if signal == 1:
                exit_price = price * (1 + self.take_profit_pct) if np.random.rand() > 0.5 else price * (1 - self.stop_loss_pct)
            else:
                exit_price = price * (1 - self.take_profit_pct) if np.random.rand() > 0.5 else price * (1 + self.stop_loss_pct)
            commission = shares * self.commission_per_share
            pnl = (exit_price - price) * shares * signal - commission

            trade = {
                "ticker": ticker,
                "action": "buy" if signal == 1 else "sell",
                "price": price,
                "shares": shares,
                "pnl": pnl,
                "order_id": f"sim_{ticker}_{np.random.randint(1000)}"
            }
            logger.debug(f"Simulated trade: {trade}")
            return trade
        except Exception as e:
            logger.error(f"Error simulating order for {ticker}: {e}")
            return None

    def execute_trade(self, ticker: str, signal: int, price: float, position_size: float, api: TradingClient) -> Optional[Dict]:
        """
        Execute a trade via Alpaca API for paper/live modes.
        Checks current position and asset shortability before execution.

        Args:
            ticker (str): Ticker symbol.
            signal (int): 1 (buy), -1 (sell), 0 (hold).
            price (float): Entry price (for TP/SL; market order uses current price).
            position_size (float): Number of shares.
            api (TradingClient): Alpaca trading client.

        Returns:
            Optional[Dict]: Trade details (ticker, action, price, shares, pnl, order_id) or None if invalid/skipped.
        """
        try:
            if not isinstance(position_size, (int, float)):
                logger.error(f"Invalid position_size type for {ticker}: {type(position_size)}")
                return None
            if not isinstance(price, (int, float)):
                logger.error(f"Invalid price type for {ticker}: {type(price)}")
                return None
            if not isinstance(api, TradingClient):
                logger.error(f"Invalid api type for {ticker}: {type(api)}")
                return None

            if signal not in [1, -1]:
                logger.debug(f"Invalid signal for {ticker}: {signal}")
                return None

            shares = position_size / price if price > 0 else 0
            if shares <= 0:
                logger.warning(f"Invalid position size for {ticker}: {shares} (position_size={position_size}, price={price})")
                return None

            positions = api.get_all_positions()
            current_pos = next((p for p in positions if p.symbol == ticker), None)
            current_qty = float(current_pos.qty) if current_pos else 0.0

            if self.long_only:
                if signal == 1 and current_qty > 0:
                    logger.debug(f"Skipping buy for {ticker}: already holding {current_qty} shares in long-only mode")
                    return None
                if signal == -1 and current_qty <= 0:
                    logger.debug(f"Skipping sell for {ticker}: no position to close in long-only mode")
                    return None
                if signal == -1:
                    shares = min(shares, current_qty)

            if signal == -1 and current_qty >= 0:
                asset = api.get_asset(ticker)
                if not asset.shortable:
                    logger.warning(f"Cannot short {ticker}: asset not shortable")
                    return None

            # Handle non-fractionable assets
            asset = api.get_asset(ticker)
            if not asset.fractionable:
                shares = int(shares)  # Round down to whole shares
                if shares <= 0:
                    logger.warning(f"Skipping {ticker}: shares rounded to {shares} (non-fractionable)")
                    return None
                logger.debug(f"Rounded shares for non-fractionable {ticker}: {shares}")

            side = OrderSide.BUY if signal == 1 else OrderSide.SELL
            commission = shares * self.commission_per_share

            order_params = {
                "symbol": ticker,
                "qty": shares,
                "side": side,
                "time_in_force": TimeInForce.DAY,
            }

            if self.use_bracket_orders:
                if signal == 1:
                    tp_price = price * (1 + self.take_profit_pct)
                    sl_price = price * (1 - self.stop_loss_pct)
                else:
                    tp_price = price * (1 - self.take_profit_pct)
                    sl_price = price * (1 + self.stop_loss_pct)
                order_params.update({
                    "take_profit": {"limit_price": tp_price},
                    "stop_loss": {"stop_price": sl_price}
                })

            order_req = MarketOrderRequest(**order_params)
            submitted_order = api.submit_order(order_req)
            logger.info(f"Submitted {'bracket' if self.use_bracket_orders else 'market'} order for {ticker}: id={submitted_order.id}, side={side}, qty={shares}")

            trade = {
                "ticker": ticker,
                "action": "buy" if signal == 1 else "sell",
                "price": price,
                "shares": shares,
                "pnl": -commission,
                "order_id": str(submitted_order.id),
                "initial_price": price
            }
            return trade
        except Exception as e:
            logger.error(f"Error executing trade for {ticker}: {e}")
            return None
