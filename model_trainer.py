"""
Concurrent model training with joblib and model caching in models/ folder.
"""
from typing import Dict, Any, List
import pandas as pd
import os
import pickle
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from joblib import Parallel, delayed
from loguru import logger


class ModelTrainer:
    """
    Trains Random Forest models and caches them in models/{ticker}.pkl.

    Loads from cache if available and not stale; trains and saves otherwise.

    Args:
        config (Dict): Loaded config with cache_models, cache_staleness_days, etc.
    """
    def __init__(self, config: Dict):
        self.config = config
        self.model_dir = "models"
        os.makedirs(self.model_dir, exist_ok=True)  # Ensure model dir exists

    def _get_model_path(self, ticker: str) -> str:
        """
        Generate model file path.

        Args:
            ticker (str): Stock symbol.

        Returns:
            str: Full path to pickled model (e.g., models/AAPL.pkl).
        """
        return os.path.join(self.model_dir, f"{ticker}.pkl")

    def _is_model_stale(self, file_path: str) -> bool:
        """
        Check if model file is stale (older than cache_staleness_days).

        Args:
            file_path (str): Path to model file.

        Returns:
            bool: True if stale or missing.
        """
        if not os.path.exists(file_path):
            return True
        model_age = datetime.now() - datetime.fromtimestamp(os.path.getmtime(file_path))
        staleness_days = self.config.get("cache_staleness_days", 7)
        return model_age > timedelta(days=staleness_days)

    def _load_model_from_cache(self, ticker: str) -> Optional[Any]:
        """
        Load model from cache if available and not stale.

        Args:
            ticker (str): Stock symbol.

        Returns:
            Optional[Any]: Loaded model or None if stale/missing.
        """
        if not self.config.get("cache_models", True):
            return None
        file_path = self._get_model_path(ticker)
        if self._is_model_stale(file_path):
            logger.info(f"Model cache stale for {ticker}; will retrain.")
            return None
        try:
            with open(file_path, "rb") as f:
                model = pickle.load(f)
            logger.info(f"Loaded cached model for {ticker}.")
            return model
        except Exception as e:
            logger.warning(f"Model cache load failed for {ticker}: {e}; will retrain.")
            return None

    def _save_model_to_cache(self, ticker: str, model: Any) -> None:
        """
        Save model to cache.

        Args:
            ticker (str): Stock symbol.
            model: Trained model to cache.
        """
        if not self.config.get("cache_models", True):
            return
        file_path = self._get_model_path(ticker)
        try:
            with open(file_path, "wb") as f:
                pickle.dump(model, f)
            logger.info(f"Saved model to cache for {ticker}.")
        except Exception as e:
            logger.error(f"Model cache save failed for {ticker}: {e}")

    def train_model(self, data: pd.DataFrame, ticker: str) -> Any:
        """
        Train a single Random Forest model or load from cache.

        Args:
            data (pd.DataFrame): Input data with OHLCV and indicators.
            ticker (str): Stock symbol.

        Returns:
            Any: Trained or cached model, or None if insufficient data.
        """
        # Check cache first
        cached_model = self._load_model_from_cache(ticker)
        if cached_model is not None:
            return cached_model

        if len(data) < self.config["lookback_period"]:
            logger.warning(f"Not enough data for {ticker}: {len(data)} rows")
            return None

        data = data.copy()
        data["sma20"] = data["close"].rolling(window=20).mean()
        data["rsi14"] = self.compute_rsi(data["close"], 14)
        data[["macd", "signal", "hist"]] = self.compute_macd(data["close"])
        data["volatility"] = data["close"].pct_change().rolling(window=20).std()
        data = data.dropna()

        features = self.config["train_features"]
        target = self.config["train_target"]
        X = data[features]
        y = data[target].shift(-1)
        X = X[:-1]
        y = y[:-1]

        if len(X) < 10:
            logger.warning(f"Too few samples for {ticker}: {len(X)}")
            return None

        X_train, _, y_train, _ = train_test_split(X, y, train_size=self.config["train_split"], shuffle=False)
        model = RandomForestRegressor(
            n_estimators=self.config["n_estimators"], max_depth=self.config["max_depth"], random_state=42
        )
        model.fit(X_train, y_train)
        logger.info(f"Trained model for {ticker}: {len(X_train)} samples")
        self._save_model_to_cache(ticker, model)
        return model

    def train_models_concurrent(self, data: Dict[str, pd.DataFrame], tickers: List[str]) -> Dict[str, Any]:
        """
        Train models concurrently, using cache where available.

        Args:
            data (Dict[str, pd.DataFrame]): Historical data for tickers.
            tickers (List[str]): List of symbols.

        Returns:
            Dict[str, Any]: {ticker: model} for successfully trained/loaded models.
        """
        results = Parallel(n_jobs=self.config["parallel_jobs"])(
            delayed(self.train_model)(data.get(ticker, pd.DataFrame()), ticker) for ticker in tickers
        )
        return {ticker: model for ticker, model in zip(tickers, results) if model is not None}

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