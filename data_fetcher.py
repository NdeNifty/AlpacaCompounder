"""
Data fetching module for the trading bot.
"""
from typing import Dict, List
import pandas as pd
from loguru import logger
import yfinance as yf
from datetime import datetime, timedelta
import time
import os


class DataFetcher:
    """
    Fetches historical market data for specified tickers.

    Args:
        config (Dict): Configuration dictionary with data settings.
    """
    def __init__(self, config: Dict):
        self.config = config
        self.timeframe = config.get("timeframe", "1h")
        end = datetime.now()
        start = end - timedelta(days=365 * config.get("historical_years", 1))
        self.start_date = start.strftime("%Y-%m-%d")
        self.end_date = end.strftime("%Y-%m-%d")
        self.cache_dir = config.get("cache_dir", "data_cache")
        if self.config.get("enable_caching", True) and not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)
        logger.info(f"DataFetcher initialized with timeframe: {self.timeframe}, start_date: {self.start_date}, end_date: {self.end_date}")

    async def get_tickers(self) -> List[str]:
        """
        Retrieve the list of tickers to trade.

        Returns:
            List[str]: List of ticker symbols.
        """
        try:
            tickers = self.config.get("tickers", [])
            if not tickers:
                logger.warning("No tickers specified in config; using default list.")
                tickers = ["SPY", "QQQ", "IWM", "AAPL", "MSFT"]
            logger.info(f"Using curated tickers from config: {tickers[:5]}{'...' if len(tickers) > 5 else ''}")
            return tickers
        except Exception as e:
            logger.error(f"Error getting tickers: {e}")
            return []

    def _load_data_from_cache(self, ticker: str) -> pd.DataFrame:
        """
        Load cached data for a ticker from CSV.

        Args:
            ticker (str): Ticker symbol.

        Returns:
            pd.DataFrame: Cached data or empty DataFrame if not found.
        """
        cache_path = os.path.join(self.cache_dir, f"{ticker}.csv")
        if os.path.exists(cache_path):
            try:
                df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
                logger.debug(f"Loaded cached data for {ticker}: {len(df)} rows")
                return df
            except Exception as e:
                logger.error(f"Error loading cached data for {ticker}: {e}")
        return pd.DataFrame()

    def _save_data_to_cache(self, ticker: str, df: pd.DataFrame) -> None:
        """
        Save data to CSV cache.

        Args:
            ticker (str): Ticker symbol.
            df (pd.DataFrame): Data to cache.
        """
        cache_path = os.path.join(self.cache_dir, f"{ticker}.csv")
        try:
            df.to_csv(cache_path)
            logger.debug(f"Saved data to cache for {ticker}: {len(df)} rows")
        except Exception as e:
            logger.error(f"Error saving data to cache for {ticker}: {e}")

    async def get_historical_data(self, tickers: List[str], update: bool = False) -> Dict[str, pd.DataFrame]:
        """
        Fetch historical OHLCV data for the given tickers with retries and caching.

        Args:
            tickers (List[str]): List of ticker symbols.
            update (bool): If True, append latest data only.

        Returns:
            Dict[str, pd.DataFrame]: Dictionary of ticker to historical data DataFrame.
        """
        data = {}
        batch_size = self.config.get("batch_size", 200)
        required_columns = ["open", "high", "low", "close", "volume"]
        max_retries = 6
        retry_delay = 2

        for i in range(0, len(tickers), batch_size):
            batch = tickers[i:i + batch_size]
            for ticker in batch:
                df = self._load_data_from_cache(ticker) if self.config.get("enable_caching") else pd.DataFrame()
                start = self.start_date if not update or df.empty else (df.index[-1] + timedelta(hours=1)).strftime("%Y-%m-%d")
                for attempt in range(max_retries):
                    try:
                        new_df = yf.download(
                            ticker,
                            start=start,
                            end=self.end_date,
                            interval=self.timeframe,
                            auto_adjust=True,
                            threads=True
                        )
                        logger.debug(f"yfinance response for {ticker}: type={type(new_df)}, shape={new_df.shape if isinstance(new_df, pd.DataFrame) else 'N/A'}, columns={new_df.columns if hasattr(new_df, 'columns') else new_df}")
                        if new_df.empty:
                            logger.warning(f"No data returned for {ticker} on attempt {attempt + 1}")
                            break
                        if not isinstance(new_df, pd.DataFrame):
                            logger.error(f"Unexpected data type for {ticker} on attempt {attempt + 1}: {type(new_df)}")
                            if attempt < max_retries - 1:
                                time.sleep(retry_delay * (2 ** attempt))
                            continue
                        # Handle potential MultiIndex columns
                        if isinstance(new_df.columns, pd.MultiIndex):
                            logger.debug(f"MultiIndex columns detected for {ticker}; flattening to level 0.")
                            new_df.columns = new_df.columns.get_level_values(0)
                        if not all(isinstance(col, str) for col in new_df.columns):
                            logger.error(f"Non-string columns for {ticker} on attempt {attempt + 1}: {new_df.columns}")
                            if attempt < max_retries - 1:
                                time.sleep(retry_delay * (2 ** attempt))
                            continue
                        new_df.columns = [col.lower() for col in new_df.columns]
                        column_map = {"adj close": "close"}
                        new_df = new_df.rename(columns=column_map)
                        missing_cols = [col for col in required_columns if col not in new_df.columns]
                        if missing_cols:
                            logger.error(f"Missing required columns for {ticker} on attempt {attempt + 1}: {missing_cols}")
                            if attempt < max_retries - 1:
                                time.sleep(retry_delay * (2 ** attempt))
                            continue
                        new_df = new_df[required_columns]
                        if not df.empty:
                            df = pd.concat([df, new_df])
                        else:
                            df = new_df
                        df = df[~df.index.duplicated(keep='last')]
                        data[ticker] = df
                        if self.config.get("enable_caching"):
                            self._save_data_to_cache(ticker, df)
                        logger.info(f"Loaded/updated {len(df)} rows for {ticker} from {start} to {self.end_date}.")
                        break
                    except Exception as e:
                        logger.error(f"Error fetching data for {ticker} on attempt {attempt + 1}: {e}")
                        if attempt < max_retries - 1:
                            time.sleep(retry_delay * (2 ** attempt))
                            continue
                        break
        return data

    def select_top_stocks(self, data: Dict[str, pd.DataFrame], n: int = None) -> List[str]:
        """
        Select the top N stocks based on return / volatility score.

        Args:
            data (Dict[str, pd.DataFrame]): Historical data for each ticker.
            n (int): Number of stocks to select (uses config if None).

        Returns:
            List[str]: List of selected ticker symbols.
        """
        try:
            n = n or self.config.get("num_top_stocks", 5)
            lookback_hours = self.config.get("score_lookback_days", 30) * self.config.get("trading_hours_per_day", 7)
            scores = {}
            for ticker, df in data.items():
                if len(df) < lookback_hours:
                    continue
                recent = df.tail(lookback_hours)
                returns = recent["close"].pct_change().dropna()
                if len(returns) == 0:
                    continue
                mean_ret = returns.mean()
                vol = returns.std()
                score = mean_ret / vol if vol != 0 else 0
                scores[ticker] = score
            sorted_tickers = sorted(scores, key=scores.get, reverse=True)[:n]
            logger.info(f"Top {len(sorted_tickers)} stocks by return/volatility: {sorted_tickers}")
            return sorted_tickers
        except Exception as e:
            logger.error(f"Error selecting top stocks: {e}")
            return list(data.keys())[:n]