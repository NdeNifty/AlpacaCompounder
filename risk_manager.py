"""
Risk management module for calculating position sizes and managing capital.
"""
from typing import Dict
from loguru import logger


class RiskManager:
    """
    Manages position sizing and risk for the trading bot.

    Args:
        config (Dict): Configuration dictionary with risk settings.
    """
    def __init__(self, config: Dict):
        self.config = config
        self.initial_capital = config.get("initial_capital", 10000.0)
        self.max_risk_per_trade = config.get("max_risk_per_trade", 0.02)
        self.max_position_size = config.get("max_position_size", 0.5)
        self.capital = self.initial_capital
        logger.info(f"RiskManager initialized with capital={self.initial_capital}, max_risk_per_trade={self.max_risk_per_trade}")

    def calculate_position_size(self, portfolio_value: float, price: float) -> float:
        """
        Calculate position size based on risk parameters.

        Args:
            portfolio_value (float): Current portfolio value.
            price (float): Current stock price.

        Returns:
            float: Number of shares to trade.
        """
        try:
            if price <= 0:
                logger.warning(f"Invalid price: {price}")
                return 0.0

            # Calculate max risk in dollars
            risk_per_trade = portfolio_value * self.max_risk_per_trade
            # Simplified: assume risk is based on stop-loss percentage
            stop_loss_pct = self.config.get("stop_loss_pct", 0.05)
            risk_per_share = price * stop_loss_pct
            if risk_per_share <= 0:
                logger.warning(f"Invalid risk per share: {risk_per_share}")
                return 0.0

            # Calculate shares based on risk
            shares = risk_per_trade / risk_per_share
            # Cap by max position size
            max_shares = (portfolio_value * self.max_position_size) / price
            shares = min(shares, max_shares)

            if shares <= 0:
                logger.warning(f"Calculated shares <= 0 for price={price}")
                return 0.0

            logger.debug(f"Calculated position size: {shares} shares for price={price}")
            return shares
        except Exception as e:
            logger.error(f"Error calculating position size: {e}")
            return 0.0