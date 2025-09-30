"""
Implements the ML Momentum Strategy for generating trading signals.
"""
from typing import Dict, Optional
import pandas as pd
import numpy as np
from loguru import logger

class MLMomentumStrategy:
    """
    Generates trading signals based on ML predictions and technical indicators.

    Args:
        config (Dict): Configuration dictionary with strategy settings.
    """
    def __init__(self, config: Dict):
        self.config = config
        self.long_only = config.get("long_only", True)
        self.signal_threshold = config.get("signal_threshold", 0.5)
        logger.info(f"MLMomentumStrategy initialized with long_only={self.long_only}")

    def _calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate technical indicators for the DataFrame.

        Args:
            df (pd.DataFrame): Input DataFrame with OHLCV data.

        Returns:
            pd.DataFrame: DataFrame with additional indicator columns.
        """
        try:
            df = df.copy()
            df["returns"] = df["close"].pct_change()
            df["volatility"] = df["returns"].rolling(window=20).std() * np.sqrt(252)
            df["sma"] = df["close"].rolling(window=20).mean()
            delta = df["close"].diff()
            gain = delta.where(delta > 0, 0).rolling(window=14).mean()
            loss = -delta.where(delta < 0, 0).rolling(window=14).mean()
            rs = gain / loss
            df["rsi"] = 100 - (100 / (1 + rs))
            exp1 = df["close"].ewm(span=12, adjust=False).mean()
            exp2 = df["close"].ewm(span=26, adjust=False).mean()
            df["macd"] = exp1 - exp2
            logger.debug(f"Calculated indicators for DataFrame: {list(df.columns)}")
            return df
        except Exception as e:
            logger.error(f"Error calculating indicators: {e}")
            return df

    def generate_signals(self, df: pd.DataFrame, predictions: np.ndarray, config: Dict) -> Optional[pd.DataFrame]:
        """
        Generate trading signals based on ML predictions and indicators.

        Args:
            df (pd.DataFrame): DataFrame with OHLCV and indicator data.
            predictions (np.ndarray): ML model predictions.
            config (Dict): Configuration dictionary.

        Returns:
            Optional[pd.DataFrame]: DataFrame with signals and prices, or None if invalid.
        """
        try:
            df = self._calculate_indicators(df)
            if df.empty:
                logger.warning("Empty DataFrame after calculating indicators")
                return None

            # Handle prediction length mismatch
            if len(predictions) != len(df):
                logger.warning(f"Predictions length ({len(predictions)}) does not match DataFrame length ({len(df)})")
                if len(predictions) == 1:
                    # Single prediction: apply to the last row
                    df = df.tail(1)
                    predictions = np.array([predictions[0]])
                elif len(predictions) < len(df):
                    # Pad predictions with zeros for earlier rows
                    pad_length = len(df) - len(predictions)
                    predictions = np.pad(predictions, (pad_length, 0), mode="constant", constant_values=0.0)
                else:
                    # Truncate predictions to match DataFrame
                    predictions = predictions[-len(df):]

            signals = pd.DataFrame(index=df.index)
            signals["price"] = df["close"]
            signals["prediction"] = predictions

            # Generate signals based on prediction threshold
            signals["signal"] = 0
            signals.loc[signals["prediction"] > self.signal_threshold, "signal"] = 1
            signals.loc[signals["prediction"] < -self.signal_threshold, "signal"] = -1

            # In long_only mode, suppress sell signals unless position exists
            if self.long_only:
                signals.loc[signals["signal"] == -1, "signal"] = 0

            signals["signal"] = signals["signal"].astype(int)
            logger.debug(f"Generated {len(signals)} signals")
            return signals
        except Exception as e:
            logger.error(f"Error generating signals: {e}")
            return None
