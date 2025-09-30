"""
Manages portfolio tracking and trade monitoring for the trading bot.
"""
from typing import Dict, List, Optional
from loguru import logger
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderStatus
import pandas as pd

class PortfolioManager:
    """
    Tracks open positions, order statuses, and calculates realized PnL.

    Args:
        config (Dict): Configuration dictionary with trading settings.
        api (TradingClient): Alpaca trading client for querying orders and positions.
    """
    def __init__(self, config: Dict, api: TradingClient):
        self.config = config
        self.api = api
        self.positions = {}  # Dict[ticker, shares]
        self.orders = {}  # Dict[order_id, Dict[ticker, status, fill_price, qty]]
        self.trades = []  # List of completed trades with realized PnL
        logger.info("PortfolioManager initialized")

    def update_positions(self) -> None:
        """
        Update current positions from Alpaca API.
        """
        try:
            positions = self.api.get_all_positions()
            self.positions = {pos.symbol: float(pos.qty) for pos in positions}
            logger.debug(f"Updated positions: {self.positions}")
        except Exception as e:
            logger.error(f"Error updating positions: {e}")

    def track_order(self, order: Dict) -> None:
        """
        Track a new order submitted by OrderManager.

        Args:
            order (Dict): Order details (ticker, action, price, shares, pnl, order_id).
        """
        try:
            order_id = order.get("order_id")
            if not order_id:
                logger.warning(f"No order_id in order: {order}")
                return
            self.orders[order_id] = {
                "ticker": order["ticker"],
                "status": "submitted",
                "fill_price": None,
                "qty": order["shares"],
                "initial_pnl": order["pnl"]  # Commission
            }
            logger.debug(f"Tracking order: {order_id} for {order['ticker']}")
        except Exception as e:
            logger.error(f"Error tracking order: {e}")

    def update_order_status(self) -> None:
        """
        Check status of all tracked orders and update realized PnL for completed trades.
        """
        try:
            for order_id, order_info in list(self.orders.items()):
                ticker = order_info["ticker"]
                order = self.api.get_order_by_id(order_id)
                order_info["status"] = order.status

                if order.status in [OrderStatus.FILLED, OrderStatus.PARTIALLY_FILLED]:
                    fill_price = float(order.filled_avg_price) if order.filled_avg_price else order_info["fill_price"]
                    order_info["fill_price"] = fill_price
                    logger.debug(f"Order {order_id} for {ticker} filled at {fill_price}")

                elif order.status in [OrderStatus.CANCELED, OrderStatus.EXPIRED]:
                    logger.debug(f"Order {order_id} for {ticker} {order.status.lower()}")
                    del self.orders[order_id]

                elif order.status == OrderStatus.STOPPED:
                    # Assume stop-loss triggered at stop_price
                    stop_price = float(order.stop_price) if order.stop_price else order_info["fill_price"]
                    qty = order_info["qty"]
                    initial_price = order_info.get("initial_price", 0.0)
                    side = OrderSide.BUY if order_info["initial_pnl"] < 0 else OrderSide.SELL
                    realized_pnl = (stop_price - initial_price) * qty * (1 if side == OrderSide.BUY else -1) - abs(order_info["initial_pnl"])
                    self.trades.append({
                        "ticker": ticker,
                        "qty": qty,
                        "entry_price": initial_price,
                        "exit_price": stop_price,
                        "pnl": realized_pnl,
                        "status": "stop_loss"
                    })
                    logger.info(f"Trade closed for {ticker}: stop-loss, pnl={realized_pnl}")
                    del self.orders[order_id]

                elif order.status == OrderStatus.TAKE_PROFIT:
                    # Assume take-profit triggered at limit_price
                    tp_price = float(order.limit_price) if order.limit_price else order_info["fill_price"]
                    qty = order_info["qty"]
                    initial_price = order_info.get("initial_price", 0.0)
                    side = OrderSide.BUY if order_info["initial_pnl"] < 0 else OrderSide.SELL
                    realized_pnl = (tp_price - initial_price) * qty * (1 if side == OrderSide.BUY else -1) - abs(order_info["initial_pnl"])
                    self.trades.append({
                        "ticker": ticker,
                        "qty": qty,
                        "entry_price": initial_price,
                        "exit_price": tp_price,
                        "pnl": realized_pnl,
                        "status": "take_profit"
                    })
                    logger.info(f"Trade closed for {ticker}: take-profit, pnl={realized_pnl}")
                    del self.orders[order_id]

            self.update_positions()
        except Exception as e:
            logger.error(f"Error updating order status: {e}")

    def get_portfolio_summary(self) -> Dict:
        """
        Get a summary of the portfolio, including open positions and realized PnL.

        Returns:
            Dict: Portfolio summary with positions, trades, and total PnL.
        """
        try:
            total_pnl = sum(trade["pnl"] for trade in self.trades)
            return {
                "positions": self.positions,
                "open_orders": {k: v for k, v in self.orders.items() if v["status"] not in ["filled", "canceled", "expired"]},
                "completed_trades": self.trades,
                "total_pnl": total_pnl
            }
        except Exception as e:
            logger.error(f"Error generating portfolio summary: {e}")
            return {}
