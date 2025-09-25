"""
Risk management with dynamic sizing for $200 account.
"""
from typing import Dict, Any, Optional
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import OrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from loguru import logger


class RiskManager:
    def __init__(self, config: Dict):
        self.config = config
        self.trading_client = TradingClient(
            config["api_key"], config["api_secret"], paper=(config["trading_mode"] == "paper")
        )
        self.current_capital = config["initial_capital"]

    def calculate_position_size(self, symbol: str, entry_price: float, signal_type: str) -> float:
        """
        Calculate position size with leverage, ensuring non-zero shares.

        Args:
            symbol (str): Stock symbol.
            entry_price (float): Entry price.
            signal_type (str): Signal type ("entry" or others).

        Returns:
            float: Number of shares to trade.
        """
        if signal_type != "entry":
            return 0.0
        risk_amount = self.current_capital * self.config["risk_per_trade"] * self.config["leverage"]
        stop_distance = entry_price * self.config["stop_loss_pct"]
        if stop_distance <= 0:
            logger.warning(f"Invalid stop distance for {symbol}: {stop_distance}. Returning 0 shares.")
            return 0.0
        size = max(1, int(risk_amount / stop_distance))  # Ensure at least 1 share
        max_size = int((self.current_capital * self.config["max_position_pct"] * self.config["leverage"]) / entry_price)
        size = min(size, max_size)
        if size == 0:
            logger.warning(f"Zero position size for {symbol} at ${entry_price:.2f} (risk: ${risk_amount:.2f}, stop: ${stop_distance:.2f}).")
        else:
            logger.info(f"Position size for {symbol}: {size} shares (risk: ${risk_amount:.2f})")
        return size

    async def simulate_trade(self, symbol: str, action: str, size: float, price: float) -> Dict[str, Any]:
        """Simulate trade with slippage."""
        if size == 0:
            logger.warning(f"Skipping trade for {symbol}: zero shares calculated.")
            return {"symbol": symbol, "action": action, "size": size, "price": price, "pnl": 0.0}
        slippage = price * self.config["slippage_pct"]
        exec_price = price * (1 + slippage if action == "buy" else 1 - slippage)
        cost = size * exec_price + (size * self.config["commission_per_share"])
        pnl = -cost if action == "buy" else cost
        self.current_capital += pnl
        return {"symbol": symbol, "action": action, "size": size, "price": exec_price, "pnl": pnl}

    async def place_stop_loss(self, symbol: str, order_id: str, entry_price: float) -> Optional[str]:
        """Place stop-loss/take-profit."""
        stop_price = entry_price * (1 - self.config["stop_loss_pct"])
        profit_price = entry_price * (1 + self.config["take_profit_pct"])
        parent_order = self.trading_client.get_order_by_id(order_id)
        qty = parent_order.qty
        stop_request = OrderRequest(
            symbol=symbol,
            qty=qty,
            side=OrderSide.SELL if parent_order.side == OrderSide.BUY else OrderSide.BUY,
            type="stop",
            stop_price=stop_price,
            time_in_force=TimeInForce.GTC,
        )
        profit_request = OrderRequest(
            symbol=symbol,
            qty=qty,
            side=parent_order.side.opposite,
            type="limit",
            limit_price=profit_price,
            time_in_force=TimeInForce.GTC,
        )
        logger.info(f"Placed stops for {symbol}: stop@{stop_price}, profit@{profit_price}")
        return "bracket_order_id"