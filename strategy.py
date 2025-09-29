"""
Trading strategy module for generating buy/sell signals based on ML predictions.
"""
from typing import Dict, Optional
import pandas as pd
import numpy as np
from loguru import logger


class MLMomentumStrategy:
    """
    Machine learning momentum strategy for generating trading signals.

    Args:
        config (Dict): Configuration dictionary with strategy settings.
    """
    def __init__(self, config: Dict):
        self.config = config
        self.sma_period = config.get("sma_period", 20)
        self.rsi_period = config.get("rsi_period", 14)
        self.macd_fast = config.get("macd_fast", 12)
        self.macd_slow = config.get("macd_slow", 26)
        self.signal_threshold = config.get("signal_threshold", 0.01)
        logger.info(f"MLMomentumStrategy initialized with sma_period={self.sma_period}, rsi_period={self.rsi_period}")

    def _calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate technical indicators for the input DataFrame.

        Args:
            df (pd.DataFrame): Input data with OHLCV columns.

        Returns:
            pd.DataFrame: DataFrame with additional indicator columns.
        """
        try:
            df = df.copy()
            df["returns"] = df["close"].pct_change()
            df["volatility"] = df["returns"].rolling(window=20).std()
            df["sma"] = df["close"].rolling(window=self.sma_period).mean()
            df["rsi"] = self._compute_rsi(df["close"], self.rsi_period)
            df["macd"] = self._compute_macd(df["close"])
            df = df.dropna()
            logger.debug(f"Calculated indicators for DataFrame: {df.columns.tolist()}")
            return df
        except Exception as e:
            logger.error(f"Error calculating indicators: {e}")
            return df

    def _compute_rsi(self, prices: pd.Series, period: int) -> pd.Series:
        """
        Compute Relative Strength Index (RSI).

        Args:
            prices (pd.Series): Price series.
            period (int): RSI period.

        Returns:
            pd.Series: RSI values.
        """
        delta = prices.diff()
        gain = delta.where(delta > 0, 0).rolling(window=period).mean()
        loss = -delta.where(delta < 0, 0).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    def _compute_macd(self, prices: pd.Series) -> pd.Series:
        """
        Compute MACD (Moving Average Convergence Divergence).

        Args:
            prices (pd.Series): Price series.

        Returns:
            pd.Series: MACD line.
        """
        ema_fast = prices.ewm(span=self.macd_fast, adjust=False).mean()
        ema_slow = prices.ewm(span=self.macd_slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        return macd

    def generate_signals(self, df: pd.DataFrame, predictions: np.ndarray, config: Dict) -> Optional[pd.DataFrame]:
        """
        Generate trading signals based on ML predictions and technical indicators.

        Args:
            df (pd.DataFrame): Historical data with OHLCV columns.
            predictions (np.ndarray): Predicted prices from ML model.
            config (Dict): Configuration dictionary with strategy settings.

        Returns:
            Optional[pd.DataFrame]: DataFrame with signal and price columns, or None if failed.
        """
        try:
            df = self._calculate_indicators(df)
            if df.empty:
                logger.error("No valid data after calculating indicators")
                return None

            # Trim DataFrame to match predictions length
            if len(predictions) != len(df):
                logger.warning(f"Predictions length ({len(predictions)}) does not match DataFrame length ({len(df)})")
                if len(predictions) < len(df):
                    df = df.iloc[-len(predictions):].copy()
                else:
                    logger.error(f"Predictions length ({len(predictions)}) exceeds DataFrame length ({len(df)})")
                    return None

            # Create signals DataFrame
            signals = pd.DataFrame(index=df.index)
            signals["price"] = df["close"]
            signals["predicted_price"] = predictions
            signals["price_change"] = signals["predicted_price"] / signals["price"] - 1
            signals["rsi"] = df["rsi"]
            signals["macd"] = df["macd"]

            # Generate buy/sell signals
            signals["signal"] = 0  # 0: hold, 1: buy, -1: sell
            buy_condition = (signals["price_change"] > self.signal_threshold) & (signals["rsi"] < 70)
            sell_condition = (signals["price_change"] < -self.signal_threshold) & (signals["rsi"] > 30)
            signals.loc[buy_condition, "signal"] = 1
            signals.loc[sell_condition, "signal"] = -1

            logger.debug(f"Generated {len(signals[signals['signal'] != 0])} signals")
            return signals[["signal", "price"]]
        except Exception as e:
            logger.error(f"Error generating signals: {e}")
            return None