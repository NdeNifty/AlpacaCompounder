"""
ML-based trading strategy.
"""
import pandas as pd
from typing import Dict, Any, Optional
from loguru import logger


class MLMomentumStrategy:
    def __init__(self, lookback: int, threshold: float):
        self.lookback = lookback
        self.threshold = threshold

    def generate_signals(self, data: pd.DataFrame, model: Optional[Any]) -> Dict[pd.Timestamp, Dict[str, Any]]:
        """
        Generate buy/sell signals using ML predictions.

        Args:
            data (pd.DataFrame): Input data with OHLCV and indicators.
            model: Trained ML model.

        Returns:
            Dict[pd.Timestamp, Dict[str, Any]]: Signals with action and price.
        """
        if len(data) < self.lookback or model is None:
            return {}

        data = data.copy()
        data["sma20"] = data["close"].rolling(window=20).mean()
        data["rsi14"] = self.compute_rsi(data["close"], 14)
        data[["macd", "signal", "hist"]] = self.compute_macd(data["close"])
        data["volatility"] = data["close"].pct_change().rolling(window=20).std()
        data = data.dropna()

        signals = {}
        features = ["close", "sma20", "rsi14", "macd", "volume", "volatility"]
        for i in range(len(data) - 1):
            timestamp = data.index[i]
            # Pass DataFrame slice to preserve feature names
            feature_df = data[features].iloc[i:i+1]
            predicted_price = model.predict(feature_df)[0]
            current_price = data["close"].iloc[i]
            action = "buy" if predicted_price > current_price * (1 + self.threshold) else "sell"
            signals[timestamp] = {"action": action, "price": current_price}

        prev_action = None
        for ts in signals:
            if prev_action == signals[ts]["action"]:
                signals[ts]["action"] = "hold"
            prev_action = signals[ts]["action"]
        return signals

    def compute_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    def compute_macd(self, prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
        ema_fast = prices.ewm(span=fast, adjust=False).mean()
        ema_slow = prices.ewm(span=slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        signal_line = macd.ewm(span=signal, adjust=False).mean()
        hist = macd - signal_line
        return pd.DataFrame({"macd": macd, "signal": signal_line, "hist": hist})