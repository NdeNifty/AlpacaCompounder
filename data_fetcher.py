"""
Data fetching with Alpaca APIs and CSV caching in data/ folder.
"""
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import asyncio
import pandas as pd
import os
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetAssetsRequest
from alpaca.trading.enums import AssetClass, AssetStatus
from loguru import logger
from utils import throttle


class DataFetcher:
    """
    Handles historical data fetching with CSV caching in data/.

    Caches data to data/{ticker}.csv for reuse.
    Loads from cache if file exists and not stale; fetches and saves otherwise.

    Args:
        config (Dict): Loaded config with enable_caching, cache_staleness_days, etc.
    """
    def __init__(self, config: Dict):
        self.config = config
        self.stock_client = StockHistoricalDataClient(
            api_key=config["api_key"], secret_key=config["api_secret"]
        )
        self.trading_client = TradingClient(
            config["api_key"], config["api_secret"], paper=(config["trading_mode"] == "paper")
        )
        self._assets_cache = None
        self.cache_dir = "data"
        os.makedirs(self.cache_dir, exist_ok=True)  # Ensure cache dir exists

    def _get_cache_path(self, ticker: str) -> str:
        """
        Generate cache file path.

        Args:
            ticker (str): Stock symbol.

        Returns:
            str: Full path to CSV file (e.g., data/AAPL.csv).
        """
        return os.path.join(self.cache_dir, f"{ticker}.csv")

    def _is_cache_stale(self, file_path: str) -> bool:
        """
        Check if cache file is stale (older than cache_staleness_days).

        Args:
            file_path (str): Path to cache file.

        Returns:
            bool: True if stale or missing.
        """
        if not os.path.exists(file_path):
            return True
        cache_age = datetime.now() - datetime.fromtimestamp(os.path.getmtime(file_path))
        staleness_days = self.config.get("cache_staleness_days", 7)
        return cache_age > timedelta(days=staleness_days)

    def _load_from_cache(self, ticker: str) -> Optional[pd.DataFrame]:
        """
        Load data from cache if available and not stale.

        Args:
            ticker (str): Stock symbol.

        Returns:
            Optional[pd.DataFrame]: Loaded DataFrame or None if stale/missing.
        """
        if not self.config.get("enable_caching", True):
            return None
        file_path = self._get_cache_path(ticker)
        if self._is_cache_stale(file_path):
            logger.info(f"Cache stale for {ticker}; will refetch.")
            return None
        try:
            df = pd.read_csv(file_path, index_col=0, parse_dates=True)
            logger.info(f"Loaded {len(df)} rows from cache for {ticker}.")
            return df
        except Exception as e:
            logger.warning(f"Cache load failed for {ticker}: {e}; will refetch.")
            return None

    def _save_to_cache(self, ticker: str, df: pd.DataFrame) -> None:
        """
        Save DataFrame to cache.

        Args:
            ticker (str): Stock symbol.
            df (pd.DataFrame): Data to cache.
        """
        if not self.config.get("enable_caching", True):
            return
        file_path = self._get_cache_path(ticker)
        try:
            df.to_csv(file_path)
            logger.info(f"Saved {len(df)} rows to cache for {ticker}.")
        except Exception as e:
            logger.error(f"Cache save failed for {ticker}: {e}")

    @throttle(rate=200, period=60)
    async def get_tickers(self) -> List[str]:
        """Fetch tradable tickers."""
        if self._assets_cache is None:
            request = GetAssetsRequest(
                asset_class=AssetClass(self.config.get("asset_class", "us_equity")),
                status=AssetStatus.ACTIVE if self.config.get("tradable_only", True) else None,
            )
            assets = self.trading_client.get_all_assets(request)
            self._assets_cache = [a for a in assets if a.tradable and a.exchange not in ["OTC"]]
            logger.info(f"Fetched {len(self._assets_cache)} assets.")

        tickers = [asset.symbol for asset in self._assets_cache]
        if self.config.get("tickers") == ["all"]:
            tickers = tickers[: self.config.get("num_stocks", len(tickers))]
        else:
            tickers = self.config.get("tickers", [])
            if self._assets_cache:
                tickers = [t for t in tickers if any(a.symbol == t for a in self._assets_cache)]
        logger.info(f"Selected {len(tickers)} tickers: {tickers[:5]}...")
        return tickers

    async def get_historical_data(self, tickers: List[str]) -> Dict[str, pd.DataFrame]:
        """
        Fetch historical bars with caching.

        Loads from data/{ticker}.csv if available/not stale; fetches/saves otherwise.

        Args:
            tickers (List[str]): List of symbols.

        Returns:
            Dict[str, pd.DataFrame]: {ticker: DataFrame}.
        """
        data = {}
        batch_size = self.config.get("batch_size", 200)
        start = datetime.strptime(self.config["start_date"], "%Y-%m-%d")
        end = datetime.strptime(self.config.get("end_date", datetime.now().strftime("%Y-%m-%d")), "%Y-%m-%d")
        
        # Map config timeframe string to TimeFrame object
        timeframe_map = {
            "1Min": TimeFrame(1, TimeFrameUnit.Minute),
            "5Min": TimeFrame(5, TimeFrameUnit.Minute),
            "15Min": TimeFrame(15, TimeFrameUnit.Minute),
            "1Hour": TimeFrame(1, TimeFrameUnit.Hour),
            "1Day": TimeFrame(1, TimeFrameUnit.Day)
        }
        timeframe_str = self.config["timeframe"]
        if timeframe_str not in timeframe_map:
            raise ValueError(f"Invalid timeframe '{timeframe_str}' in config.yaml. Supported: {list(timeframe_map.keys())}")
        timeframe = timeframe_map[timeframe_str]

        for i in range(0, len(tickers), batch_size):
            batch = tickers[i : i + batch_size]
            for ticker in batch:
                cached_df = self._load_from_cache(ticker)
                if cached_df is not None:
                    data[ticker] = cached_df
                    continue
                
                # Fetch if no cache
                request = StockBarsRequest(
                    symbol_or_symbols=[ticker],
                    timeframe=timeframe,
                    start=start,
                    end=end,
                )
                try:
                    bars = self.stock_client.get_stock_bars(request)
                    df = bars.df.xs(ticker, level="symbol") if ticker in bars.df.index.levels[0] else pd.DataFrame()
                    if not df.empty:
                        self._save_to_cache(ticker, df)
                    data[ticker] = df
                    logger.info(f"Fetched and cached {len(df)} rows for {ticker}.")
                except Exception as e:
                    logger.error(f"Failed to fetch data for {ticker}: {e}")
                    data[ticker] = pd.DataFrame()
                await asyncio.sleep(0.1)  # Rate-limit politeness
        return data

    async def select_top_stocks(self, data: Dict[str, pd.DataFrame], n: int) -> List[str]:
        """Select top N stocks by return/volatility score."""
        scores = {}
        lookback = 10
        for ticker, df in data.items():
            if len(df) < lookback:
                continue
            recent = df.tail(lookback)
            returns = recent["close"].pct_change().mean() * 100
            volatility = recent["close"].pct_change().std() * 100
            score = returns / volatility if volatility > 0 else 0
            scores[ticker] = score
        top = sorted(scores, key=scores.get, reverse=True)[:n]
        logger.info(f"Top {n} stocks: {top}")
        return top