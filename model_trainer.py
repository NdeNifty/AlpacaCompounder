"""
Model training module for the AlpacaCompounder trading bot.
Supports random_forest, gradient_boosting, and lstm models.
"""
from typing import Dict, List, Optional, Union
import pandas as pd
import numpy as np
from loguru import logger
import os
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import asyncio


class ModelTrainer:
    """
    Trains and manages machine learning models for stock price prediction.

    Args:
        config (Dict): Configuration dictionary with model settings.
    """
    def __init__(self, config: Dict):
        """
        Initialize ModelTrainer with configuration.

        Args:
            config (Dict): Configuration dictionary with model settings.
        """
        self.config = config
        self.model_cache = config.get("model_cache_dir", "model_cache")
        self.model_types = config.get("model_types", ["random_forest"])
        self.prediction_type = config.get("prediction_type", "regression")
        self.train_features = config.get("train_features", ["close", "sma", "rsi", "macd", "volume", "volatility"])
        self.train_target = config.get("train_target", "close")
        self.train_split = config.get("train_split", 0.8)
        self.lookback_period = config.get("lookback_period", 20)
        self.lstm_seq_len = config.get("lstm_seq_len", 20)
        self.lstm_epochs = config.get("lstm_epochs", 20)
        self.lstm_batch_size = config.get("lstm_batch_size", 32)
        os.makedirs(self.model_cache, exist_ok=True)
        logger.info(f"ModelTrainer initialized with model_types={self.model_types}, prediction_type={self.prediction_type}")

    def calculate_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate technical indicators (sma, rsi, macd, volatility) for the DataFrame.

        Args:
            df (pd.DataFrame): Input DataFrame with price data (open, high, low, close, volume).

        Returns:
            pd.DataFrame: DataFrame with added technical indicators.
        """
        try:
            df = df.copy()
            sma_period = self.config.get("sma_period", 20)
            rsi_period = self.config.get("rsi_period", 14)
            macd_fast = self.config.get("macd_fast", 12)
            macd_slow = self.config.get("macd_slow", 26)
            macd_signal = self.config.get("macd_signal", 9)

            # Simple Moving Average (SMA)
            df["sma"] = df["close"].rolling(window=sma_period).mean()

            # Relative Strength Index (RSI)
            delta = df["close"].diff()
            gain = delta.where(delta > 0, 0).rolling(window=rsi_period).mean()
            loss = -delta.where(delta < 0, 0).rolling(window=rsi_period).mean()
            rs = gain / loss
            df["rsi"] = 100 - (100 / (1 + rs))

            # MACD
            ema_fast = df["close"].ewm(span=macd_fast, adjust=False).mean()
            ema_slow = df["close"].ewm(span=macd_slow, adjust=False).mean()
            df["macd"] = ema_fast - ema_slow
            df["macd_signal"] = df["macd"].ewm(span=macd_signal, adjust=False).mean()

            # Volatility
            df["volatility"] = df["close"].pct_change().rolling(window=self.lookback_period).std() * np.sqrt(252)

            df = df.dropna()
            logger.debug(f"Calculated technical indicators for DataFrame: {df.columns.tolist()}")
            return df
        except Exception as e:
            logger.error(f"Error calculating technical indicators: {e}")
            return df

    async def train_model(self, df: pd.DataFrame, ticker: str, model_type: str) -> Optional[Union[RandomForestRegressor, GradientBoostingRegressor, Sequential]]:
        """
        Train a single model for a given ticker.

        Args:
            df (pd.DataFrame): DataFrame with price data and technical indicators.
            ticker (str): Ticker symbol.
            model_type (str): Model type (random_forest, gradient_boosting, lstm).

        Returns:
            Optional[Union[RandomForestRegressor, GradientBoostingRegressor, Sequential]]: Trained model or None if failed.
        """
        try:
            df = self.calculate_technical_indicators(df)
            if df.empty or len(df) < self.lookback_period:
                logger.warning(f"Insufficient data for {ticker} after calculating indicators: {len(df)} rows")
                return None

            X = df[self.train_features]
            y = df[self.train_target]
            if X.empty or y.empty:
                logger.warning(f"Empty features or target for {ticker}")
                return None

            train_size = int(len(X) * self.train_split)
            X_train, X_test = X[:train_size], X[train_size:]
            y_train, y_test = y[:train_size], y[train_size:]

            if model_type == "random_forest":
                model = RandomForestRegressor(
                    n_estimators=self.config.get("n_estimators", 100),
                    max_depth=self.config.get("max_depth", 10),
                    random_state=42
                )
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                mse = mean_squared_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                logger.debug(f"RandomForest for {ticker}: MSE={mse:.4f}, R2={r2:.4f}")

            elif model_type == "gradient_boosting":
                model = GradientBoostingRegressor(
                    n_estimators=self.config.get("n_estimators", 100),
                    max_depth=self.config.get("max_depth", 10),
                    random_state=42
                )
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                mse = mean_squared_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                logger.debug(f"GradientBoosting for {ticker}: MSE={mse:.4f}, R2={r2:.4f}")

            elif model_type == "lstm":
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)
                X_lstm = []
                y_lstm = []
                for i in range(self.lstm_seq_len, len(X_scaled)):
                    X_lstm.append(X_scaled[i - self.lstm_seq_len:i])
                    y_lstm.append(y.iloc[i])
                X_lstm = np.array(X_lstm)
                y_lstm = np.array(y_lstm)

                train_size = int(len(X_lstm) * self.train_split)
                X_train_lstm, X_test_lstm = X_lstm[:train_size], X_lstm[train_size:]
                y_train_lstm, y_test_lstm = y_lstm[:train_size], y_lstm[train_size:]

                model = Sequential([
                    LSTM(50, return_sequences=True, input_shape=(self.lstm_seq_len, len(self.train_features))),
                    Dropout(0.2),
                    LSTM(50),
                    Dropout(0.2),
                    Dense(1)
                ])
                model.compile(optimizer="adam", loss="mse")
                model.fit(
                    X_train_lstm, y_train_lstm,
                    epochs=self.lstm_epochs,
                    batch_size=self.lstm_batch_size,
                    verbose=0
                )
                y_pred = model.predict(X_test_lstm, verbose=0)
                mse = mean_squared_error(y_test_lstm, y_pred)
                r2 = r2_score(y_test_lstm, y_pred)
                logger.debug(f"LSTM for {ticker}: MSE={mse:.4f}, R2={r2:.4f}")
                joblib.dump(scaler, os.path.join(self.model_cache, f"{ticker}_{model_type}_scaler.joblib"))

            else:
                logger.error(f"Unsupported model type: {model_type}")
                return None

            model_path = os.path.join(self.model_cache, f"{ticker}_{model_type}.joblib")
            joblib.dump(model, model_path)
            logger.debug(f"Saved model for {ticker} ({model_type}) to {model_path}")
            return model
        except Exception as e:
            logger.error(f"Error training {model_type} model for {ticker}: {e}")
            return None

    async def train_models_concurrent(self, data: Dict[str, pd.DataFrame], tickers: List[str]) -> Dict[str, Dict[str, Optional[Union[RandomForestRegressor, GradientBoostingRegressor, Sequential]]]]:
        """
        Train models for multiple tickers concurrently.

        Args:
            data (Dict[str, pd.DataFrame]): Historical data for tickers.
            tickers (List[str]): List of ticker symbols.

        Returns:
            Dict[str, Dict[str, Optional[Union[RandomForestRegressor, GradientBoostingRegressor, Sequential]]]]: Trained models for each ticker and model type.
        """
        try:
            models = {ticker: {} for ticker in tickers}
            tasks = []
            for ticker in tickers:
                df = data.get(ticker)
                if df is None or df.empty:
                    logger.warning(f"No data for {ticker}; skipping model training")
                    continue
                for model_type in self.model_types:
                    tasks.append(self.train_model(df, ticker, model_type))

            results = await asyncio.gather(*tasks, return_exceptions=True)
            task_index = 0
            for ticker in tickers:
                for model_type in self.model_types:
                    result = results[task_index]
                    if isinstance(result, Exception):
                        logger.error(f"Error training {model_type} model for {ticker}: {result}")
                    else:
                        models[ticker][model_type] = result
                    task_index += 1
                    logger.debug(f"Completed training {model_type} model for {ticker}")

            logger.info(f"Trained models for {len(tickers)} tickers: {tickers}")
            return models
        except Exception as e:
            logger.error(f"Error in train_models_concurrent: {e}")
            return models

    async def predict(self, df: pd.DataFrame, ticker: str, model_type: str) -> Optional[np.ndarray]:
        """
        Generate predictions for a given ticker and model type.

        Args:
            df (pd.DataFrame): DataFrame with price data and technical indicators.
            ticker (str): Ticker symbol.
            model_type (str): Model type (random_forest, gradient_boosting, lstm).

        Returns:
            Optional[np.ndarray]: Predicted values or None if failed.
        """
        try:
            model_path = os.path.join(self.model_cache, f"{ticker}_{model_type}.joblib")
            if not os.path.exists(model_path):
                logger.warning(f"No {model_type} model found for {ticker} at {model_path}")
                return None

            df = self.calculate_technical_indicators(df)
            if df.empty or len(df) < self.lookback_period:
                logger.warning(f"Insufficient data for {ticker} after calculating indicators: {len(df)} rows")
                return None

            X = df[self.train_features]
            if X.empty:
                logger.warning(f"Empty features for {ticker}")
                return None

            model = joblib.load(model_path)
            if model_type == "lstm":
                scaler_path = os.path.join(self.model_cache, f"{ticker}_{model_type}_scaler.joblib")
                if not os.path.exists(scaler_path):
                    logger.warning(f"No scaler found for {ticker} LSTM model at {scaler_path}")
                    return None
                scaler = joblib.load(scaler_path)
                X_scaled = scaler.transform(X)
                X_lstm = np.array([X_scaled[-self.lstm_seq_len:]])
                predictions = model.predict(X_lstm, verbose=0).flatten()
            else:
                predictions = model.predict(X)

            logger.debug(f"Generated {len(predictions)} predictions for {ticker} using {model_type}")
            return predictions
        except Exception as e:
            logger.error(f"Error generating predictions for {ticker} with {model_type}: {e}")
            return None