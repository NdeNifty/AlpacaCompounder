"""
Model training module for the AlpacaCompounder trading bot.
"""
from typing import Dict, List, Optional
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, LSTM, Dense
import joblib
from concurrent.futures import ThreadPoolExecutor
import os
from loguru import logger


class ModelTrainer:
    """
    Trains and manages machine learning models for stock price prediction.

    Args:
        config (Dict): Configuration dictionary with model settings.
    """
    def __init__(self, config: Dict):
        self.config = config
        self.model_types = config.get("model_types", ["random_forest"])
        self.model_cache_dir = config.get("model_cache_dir", "model_cache")
        self.features = config.get("features", ["open", "high", "low", "close", "volume", "returns", "volatility"])
        self.target = config.get("target", "close")
        self.lstm_sequence_length = config.get("lstm_sequence_length", 10)
        self.parallel_jobs = config.get("parallel_jobs", 4)
        os.makedirs(self.model_cache_dir, exist_ok=True)
        logger.info(f"ModelTrainer initialized with model_types={self.model_types}")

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
            df = df.dropna()
            return df
        except Exception as e:
            logger.error(f"Error calculating indicators: {e}")
            return df

    def _prepare_data(self, df: pd.DataFrame, model_type: str) -> tuple:
        """
        Prepare data for model training.

        Args:
            df (pd.DataFrame): Input data with features and target.
            model_type (str): Model type (e.g., 'random_forest', 'lstm').

        Returns:
            tuple: (X, y, scaler) or (X, y, None) for LSTM.
        """
        try:
            df = self._calculate_indicators(df)
            if df.empty:
                logger.error("Empty DataFrame after indicator calculation")
                return None, None, None

            X = df[self.features].values
            y = df[self.target].values

            if model_type != "lstm":
                scaler = StandardScaler()
                X = scaler.fit_transform(X)
                return X, y, scaler
            else:
                X_seq = []
                y_seq = []
                for i in range(len(X) - self.lstm_sequence_length):
                    X_seq.append(X[i:i + self.lstm_sequence_length])
                    y_seq.append(y[i + self.lstm_sequence_length])
                return np.array(X_seq), np.array(y_seq), None
        except Exception as e:
            logger.error(f"Error preparing data: {e}")
            return None, None, None

    def _build_lstm_model(self, input_shape: tuple) -> Model:
        """
        Build an LSTM model for price prediction.

        Args:
            input_shape (tuple): Shape of input data (sequence_length, num_features).

        Returns:
            Model: Compiled Keras LSTM model.
        """
        inputs = Input(shape=input_shape)
        x = LSTM(50, return_sequences=True)(inputs)
        x = LSTM(50)(x)
        outputs = Dense(1)(x)
        model = Model(inputs, outputs)
        model.compile(optimizer="adam", loss="mse", metrics=["mse"])
        return model

    def train_model(self, df: pd.DataFrame, ticker: str, model_type: str) -> Optional[Dict]:
        """
        Train a model for a specific ticker and model type.

        Args:
            df (pd.DataFrame): Historical data for the ticker.
            ticker (str): Ticker symbol.
            model_type (str): Model type (e.g., 'random_forest', 'lstm').

        Returns:
            Optional[Dict]: Trained model and scaler (if applicable).
        """
        try:
            # Check cache first
            cached_model = self._load_model_from_cache(ticker, model_type)
            if cached_model:
                logger.info(f"Loaded cached {model_type} model for {ticker}")
                return cached_model

            # Prepare data
            X, y, scaler = self._prepare_data(df, model_type)
            if X is None or y is None:
                logger.error(f"Failed to prepare data for {ticker} ({model_type})")
                return None

            # Train model
            if model_type == "random_forest":
                model = RandomForestRegressor(n_estimators=100, random_state=42)
                model.fit(X, y)
                result = {"model": model, "scaler": scaler}
            elif model_type == "gradient_boosting":
                model = GradientBoostingRegressor(n_estimators=100, random_state=42)
                model.fit(X, y)
                result = {"model": model, "scaler": scaler}
            elif model_type == "lstm":
                model = self._build_lstm_model((self.lstm_sequence_length, len(self.features)))
                model.fit(X, y, epochs=10, batch_size=32, verbose=0)
                result = {"model": model, "scaler": None}
            else:
                logger.error(f"Unsupported model type: {model_type}")
                return None

            # Save model to cache
            self._save_model_to_cache(ticker, model_type, result)
            logger.info(f"Trained {model_type} model for {ticker}")
            return result
        except Exception as e:
            logger.error(f"Error training model for {ticker} ({model_type}): {e}")
            return None

    def _save_model_to_cache(self, ticker: str, model_type: str, result: Dict) -> None:
        """
        Save model and scaler to cache.

        Args:
            ticker (str): Ticker symbol.
            model_type (str): Model type.
            result (Dict): Dictionary containing model and scaler.
        """
        try:
            if model_type == "lstm":
                model_path = os.path.join(self.model_cache_dir, f"{ticker}_{model_type}.keras")
                result["model"].save(model_path)
            else:
                model_path = os.path.join(self.model_cache_dir, f"{ticker}_{model_type}.pkl")
                joblib.dump(result, model_path)
            logger.debug(f"Saved model for {ticker} ({model_type}) to {model_path}")
        except Exception as e:
            logger.error(f"Error saving model for {ticker} ({model_type}): {e}")

    def _load_model_from_cache(self, ticker: str, model_type: str) -> Optional[Dict]:
        """
        Load model and scaler from cache.

        Args:
            ticker (str): Ticker symbol.
            model_type (str): Model type.

        Returns:
            Optional[Dict]: Loaded model and scaler, or None if not found or error.
        """
        try:
            model_path = os.path.join(self.model_cache_dir, f"{ticker}_{model_type}.{'keras' if model_type == 'lstm' else 'pkl'}")
            if not os.path.exists(model_path):
                return None
            if model_type == "lstm":
                model = load_model(model_path)
                return {"model": model, "scaler": None}
            else:
                return joblib.load(model_path)
        except Exception as e:
            logger.error(f"Error loading cached model for {ticker} ({model_type}) from {model_path}: {e}")
            return None

    def train_models_concurrent(self, data: Dict[str, pd.DataFrame], tickers: List[str]) -> Dict[str, Dict[str, Optional[Dict]]]:
        """
        Train models for multiple tickers concurrently.

        Args:
            data (Dict[str, pd.DataFrame]): Historical data for tickers.
            tickers (List[str]): List of ticker symbols.

        Returns:
            Dict[str, Dict[str, Optional[Dict]]]: Dictionary of trained models per ticker and model type.
        """
        models = {ticker: {model_type: None for model_type in self.model_types} for ticker in tickers}
        tasks = [(ticker, model_type, data.get(ticker)) for ticker in tickers for model_type in self.model_types]

        def train_task(ticker: str, model_type: str, df: pd.DataFrame) -> tuple:
            return ticker, model_type, self.train_model(df, ticker, model_type)

        try:
            with ThreadPoolExecutor(max_workers=self.parallel_jobs) as executor:
                results = list(executor.map(lambda x: train_task(*x), tasks))
            for ticker, model_type, result in results:
                models[ticker][model_type] = result
                logger.debug(f"Completed training {model_type} model for {ticker}")
            logger.info(f"Trained models for {len(tickers)} tickers: {tickers}")
            return models
        except Exception as e:
            logger.error(f"Error in concurrent training: {e}")
            return models

    def predict(self, df: pd.DataFrame, ticker: str, model_type: str) -> Optional[np.ndarray]:
        """
        Generate predictions using a trained model.

        Args:
            df (pd.DataFrame): Input data for prediction.
            ticker (str): Ticker symbol.
            model_type (str): Model type.

        Returns:
            Optional[np.ndarray]: Predicted values or None if failed.
        """
        try:
            model_dict = self._load_model_from_cache(ticker, model_type)
            if not model_dict:
                logger.error(f"No model found for {ticker} ({model_type})")
                return None

            model = model_dict["model"]
            scaler = model_dict["scaler"]
            X, _, _ = self._prepare_data(df, model_type)
            if X is None:
                logger.error(f"Failed to prepare data for prediction for {ticker} ({model_type})")
                return None

            if model_type == "lstm":
                predictions = model.predict(X, verbose=0).flatten()
            else:
                predictions = model.predict(X)
            logger.debug(f"Generated {len(predictions)} predictions for {ticker} using {model_type}")
            return predictions
        except Exception as e:
            logger.error(f"Error generating predictions for {ticker} ({model_type}): {e}")
            return None