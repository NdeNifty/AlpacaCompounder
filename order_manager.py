"""
Order execution with Alpaca.
"""
from typing import Dict, Any, Optional
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import OrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce, OrderType
from loguru import logger


class OrderManager:
    def __init__(self, config: Dict):
        self.config = config
        self.trading_client = TradingClient(
            config["api_key"], config["api_secret"], paper=(config["trading_mode"] == "paper")
        )

    async def place_order(self, symbol: str, action: str, qty: float, price: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Place order."""
        side = OrderSide.BUY if action == "buy" else OrderSide.SELL
        order_type = OrderType.MARKET if price is None else OrderType.LIMIT
        request = OrderRequest(
            symbol=symbol,
            qty=qty,
            side=side,
            type=order_type,
            time_in_force=TimeInForce.DAY,
            limit_price=price,
        )
        try:
            order = self.trading_client.submit_order(request)
            logger.info(f"Order placed: {action} {qty} {symbol} @ {price or 'market'} | ID: {order.id}")
            return {"id": order.id, "status": order.status.value}
        except Exception as e:
            logger.error(f"Order failed for {symbol}: {e}")
            return None