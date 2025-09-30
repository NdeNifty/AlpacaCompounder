"""
Data fetching module for historical and real-time stock data.
Ensures consistent lowercase column names and robust stock selection.
"""
from typing import Dict, List, Optional
import pandas as pd
import yfinance as yf
from loguru import logger
import os
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetAssetsRequest
from alpaca.trading.enums import AssetClass
from datetime import datetime, timedelta
from dotenv import load_dotenv
import asyncio
import glob
import re


class DataFetcher:
    """
    Fetches stock list from Alpaca and historical data using yfinance with lowercase column names.
    Selects double the configured number of top stocks to ensure valid data.

    Args:
        config (Dict): Configuration dictionary with data settings.
    """
    def __init__(self, config: Dict):
        """
        Initialize DataFetcher with configuration.

        Args:
            config (Dict): Configuration dictionary with data settings.
        """
        self.config = config
        self.data_cache = config.get("cache_dir", "data_cache")
        self.start_date = config.get("start_date", "2024-09-29")
        self.end_date = config.get("end_date", "2025-09-29")
        self.interval = config.get("timeframe", "1h")
        self.data_source = config.get("data_source_preference", "yfinance")
        self.max_cache_files = config.get("max_cache_files", 2500)
        os.makedirs(self.data_cache, exist_ok=True)
        self._clean_cache()
        logger.info(f"DataFetcher initialized with interval={self.interval}, data_source={self.data_source}, mode={self.config.get('mode', 'paper')}, max_cache_files={self.max_cache_files}")

    def _clean_cache(self) -> None:
        """
        Delete excess cache files if count exceeds max_cache_files.
        """
        try:
            cache_files = glob.glob(os.path.join(self.data_cache, "*.csv"))
            if len(cache_files) > self.max_cache_files:
                sorted_files = sorted(cache_files, key=os.path.getmtime)
                files_to_delete = sorted_files[:len(cache_files) - self.max_cache_files]
                for file in files_to_delete:
                    os.remove(file)
                    logger.debug(f"Deleted old cache file: {file}")
                logger.info(f"Cleaned cache: kept {self.max_cache_files} newest files")
        except Exception as e:
            logger.error(f"Error cleaning cache: {e}")

    async def get_tickers(self) -> List[str]:
        """
        Get list of tickers from config (backtest) or Alpaca API (paper/live).
        Filters out tickers with dots (e.g., preferred shares).

        Returns:
            List[str]: List of valid ticker symbols.
        """
        try:
            mode = self.config.get("mode", "paper")
            if mode in ["paper", "live"]:
                load_dotenv()
                api_key = os.getenv("ALPACA_API_KEY")
                secret_key = os.getenv("ALPACA_API_SECRET")
                if not api_key or not secret_key:
                    logger.error(f"ALPACA_API_KEY or ALPACA_API_SECRET not found in .env for {mode} mode")
                    return self.config.get("tickers", [])

                logger.debug(f"API Key (obfuscated): {api_key[:4] + '...' if api_key else None}")
                logger.debug(f"Secret Key (obfuscated): {secret_key[:4] + '...' if secret_key else None}")
                api_url = self.config.get("live_url", "https://api.alpaca.markets") if mode == "live" else self.config.get("base_url", "https://paper-api.alpaca.markets")
                logger.debug(f"Using API URL: {api_url}, paper={mode == 'paper'}")

                api = TradingClient(
                    api_key=api_key,
                    secret_key=secret_key,
                    paper=(mode == "paper"),
                    url_override=api_url
                )
                request_params = GetAssetsRequest(
                    asset_class=AssetClass.US_EQUITY,
                    status="active"
                )
                assets = api.get_all_assets(request_params)
                tickers = [
                    asset.symbol for asset in assets
                    if (not self.config.get("exclude_otc", True) or asset.exchange in ["NYSE", "NASDAQ"])
                    and (not self.config.get("tradable_only", True) or asset.tradable)
                    and not re.search(r'\.', asset.symbol)
                ]
                logger.info(f"Retrieved {len(tickers)} tickers from Alpaca API in {mode} mode")
                return tickers
            else:
                tickers = self.config.get("tickers", [])
                tickers = [t for t in tickers if not re.search(r'\.', t)]
                logger.info(f"Retrieved tickers from config for backtest mode: {tickers}")
                return tickers
        except Exception as e:
            logger.error(f"Error retrieving tickers in {mode} mode: {e}")
            return self.config.get("tickers", [])

    async def get_historical_data(self, tickers: List[str], start_date: Optional[str] = None, end_date: Optional[str] = None, min_rows: int = 100) -> Dict[str, pd.DataFrame]:
        """
        Fetch historical data for up to max_cache_files tickers using yfinance with a 3-minute timeout per ticker.

        Args:
            tickers (List[str]): List of ticker symbols.
            start_date (Optional[str]): Start date (YYYY-MM-DD).
            end_date (Optional[str]): End date (YYYY-MM-DD).
            min_rows (int): Minimum number of rows required (default: 100).

        Returns:
            Dict[str, pd.DataFrame]: Historical data for each ticker with lowercase columns.
        """
        try:
            if not isinstance(tickers, (list, tuple)):
                logger.error(f"Invalid tickers input: {type(tickers)}; expected list or tuple")
                return {}

            start = start_date or self.start_date
            end = end_date or self.end_date
            if start_date and end_date:
                start_dt = datetime.strptime(start, "%Y-%m-%d")
                end_dt = datetime.strptime(end, "%Y-%m-%d")
                if (end_dt - start_dt).days < 7:
                    start = (end_dt - timedelta(days=7)).strftime("%Y-%m-%d")
                    logger.debug(f"Extended lookback to 7 days: start={start}")

            data = {}
            ticker_count = 0

            for ticker in tickers:
                if not isinstance(ticker, str):
                    logger.warning(f"Skipping invalid ticker: {ticker} (type: {type(ticker)})")
                    continue
                if ticker_count >= self.max_cache_files:
                    logger.info(f"Reached max_cache_files limit ({self.max_cache_files}); stopping data fetch")
                    break
                ticker_count += 1
                logger.debug(f"Processing ticker {ticker_count}/{len(tickers)}: {ticker}")

                cache_path = os.path.join(self.data_cache, f"{ticker}.csv")
                if self.config.get("enable_caching", True) and os.path.exists(cache_path):
                    try:
                        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
                        if "close" in df.columns:
                            df["close"] = pd.to_numeric(df["close"], errors="coerce")
                        elif "Close" in df.columns:
                            df["close"] = pd.to_numeric(df["Close"], errors="coerce")
                            df = df.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
                        else:
                            logger.warning(f"No 'close' or 'Close' column in cached data for {ticker}")
                            df = pd.DataFrame()
                        if not pd.api.types.is_numeric_dtype(df.get("close")) or df["close"].isna().all():
                            logger.warning(f"Invalid cached data for {ticker}: non-numeric or all NaN close prices")
                            df = pd.DataFrame()
                        else:
                            logger.debug(f"Loaded cached data for {ticker}: {len(df)} rows")
                    except Exception as e:
                        logger.warning(f"Error reading cached data for {ticker}: {e}; fetching fresh data")
                        df = pd.DataFrame()
                else:
                    df = pd.DataFrame()

                if df.empty:
                    try:
                        logger.debug(f"Starting data fetch for {ticker}")
                        async with asyncio.timeout(180):
                            df = await asyncio.to_thread(
                                yf.download, ticker, start=start, end=end, interval=self.interval, auto_adjust=False
                            )
                            logger.info(f"Fetched {len(df)} rows for {ticker} from yfinance")
                        logger.debug(f"Completed data fetch for {ticker}")
                    except asyncio.TimeoutError:
                        logger.warning(f"Timeout fetching data for {ticker} after 180 seconds; skipping")
                        continue
                    except Exception as e:
                        logger.warning(f"Error fetching data for {ticker}: {e}; skipping")
                        continue

                if df is None or df.empty:
                    logger.warning(f"No data fetched for {ticker}")
                    continue

                # Ensure lowercase column names
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                column_map = {
                    "Open": "open",
                    "High": "high",
                    "Low": "low",
                    "Close": "close",
                    "Adj Close": "adj_close",
                    "Volume": "volume"
                }
                df = df.rename(columns={k: v for k, v in column_map.items() if k in df.columns})
                required_columns = ["open", "high", "low", "close", "volume"]
                if not all(col in df.columns for col in required_columns):
                    logger.warning(f"Missing required columns for {ticker}: {df.columns.tolist()}")
                    continue
                df["open"] = pd.to_numeric(df["open"], errors="coerce")
                df["high"] = pd.to_numeric(df["high"], errors="coerce")
                df["low"] = pd.to_numeric(df["low"], errors="coerce")
                df["close"] = pd.to_numeric(df["close"], errors="coerce")
                df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
                df = df.dropna(subset=required_columns)
                df = df[df["volume"] > 0]  # Filter out zero-volume rows
                if not pd.api.types.is_numeric_dtype(df["close"]) or df["close"].isna().all():
                    logger.warning(f"Skipping {ticker}: non-numeric or all NaN close prices after fetch")
                    continue
                if len(df) < min_rows:
                    logger.warning(f"Insufficient data for {ticker}: {len(df)} rows")
                    continue

                if self.config.get("enable_caching", True):
                    self._save_data_to_cache(ticker, df)
                data[ticker] = df

            logger.info(f"Completed data fetch for {ticker_count} tickers")
            return data
        except Exception as e:
            logger.error(f"Error fetching historical data: {e}")
            return {}

    def _save_data_to_cache(self, ticker: str, df: pd.DataFrame) -> None:
        """
        Save data to cache with lowercase column names.

        Args:
            ticker (str): Ticker symbol.
            df (pd.DataFrame): DataFrame to cache.
        """
        try:
            cache_path = os.path.join(self.data_cache, f"{ticker}.csv")
            df.to_csv(cache_path)
            logger.debug(f"Saved data to {cache_path}")
        except Exception as e:
            logger.error(f"Error saving data for {ticker}: {e}")

    def select_top_stocks(self, data: Dict[str, pd.DataFrame], num_stocks: int = None) -> List[str]:
        """
        Select top stocks based on return/volatility score and liquidity filter.
        Selects 2x num_stocks and returns the top num_stocks with valid data.
        Falls back to config.tickers if insufficient valid stocks.

        Args:
            data (Dict[str, pd.DataFrame]): Historical data for tickers.
            num_stocks (int): Number of stocks to select (default: from config).

        Returns:
            List[str]: Selected ticker symbols.
        """
        try:
            num_stocks = num_stocks or self.config.get("num_top_stocks", 5)
            num_candidates = num_stocks * 2  # Select double the required stocks
            lookback_days = self.config.get("score_lookback_days", 30)
            min_avg_volume = self.config.get("min_avg_volume", 100000)
            scores = {}
            valid_tickers = 0

            for ticker, df in data.items():
                try:
                    if df is None or df.empty or len(df) < 2:
                        logger.debug(f"Skipping {ticker}: empty or insufficient data")
                        continue
                    if not pd.api.types.is_numeric_dtype(df["close"]) or df["close"].isna().all():
                        logger.debug(f"Skipping {ticker}: non-numeric or all NaN close prices")
                        continue

                    lookback = df.iloc[-int(lookback_days * self.config.get("trading_hours_per_day", 7)):]
                    if len(lookback) < 2:
                        logger.debug(f"Skipping {ticker}: insufficient lookback data ({len(lookback)} rows)")
                        continue

                    avg_volume = lookback["volume"].mean()
                    if avg_volume < min_avg_volume:
                        logger.debug(f"Skipping {ticker}: average volume {avg_volume:.0f} below minimum {min_avg_volume}")
                        continue

                    returns = lookback["close"].pct_change().dropna()
                    if returns.empty:
                        logger.debug(f"Skipping {ticker}: no valid returns after pct_change")
                        continue

                    avg_return = returns.mean()
                    volatility = returns.std()
                    if pd.isna(avg_return) or pd.isna(volatility):
                        logger.debug(f"Skipping {ticker}: invalid avg_return ({avg_return}) or volatility ({volatility})")
                        continue

                    score = avg_return / volatility if volatility != 0 else 0
                    scores[ticker] = score
                    valid_tickers += 1
                    logger.debug(f"Calculated score for {ticker}: {score}")
                except Exception as e:
                    logger.warning(f"Error processing {ticker} in select_top_stocks: {e}")
                    continue

            logger.info(f"Valid tickers processed: {valid_tickers}")
            if not scores:
                logger.warning("No valid stocks selected; falling back to config.tickers")
                return self.config.get("tickers", [])[:num_stocks]

            # Select top 2x num_stocks candidates
            sorted_tickers = sorted(scores, key=scores.get, reverse=True)[:num_candidates]
            logger.debug(f"Selected {len(sorted_tickers)} candidate stocks: {sorted_tickers}")

            # Validate data for candidates and select top num_stocks with valid data
            valid_stocks = []
            candidate_data = {}
            for ticker in sorted_tickers:
                if ticker in data:
                    df = data[ticker]
                    required_columns = ["open", "high", "low", "close", "volume"]
                    if (all(col in df.columns for col in required_columns) and
                        len(df) >= self.config.get("lookback_period", 20) and
                        pd.api.types.is_numeric_dtype(df["close"]) and
                        not df["close"].isna().all()):
                        valid_stocks.append(ticker)
                        candidate_data[ticker] = df
                        if len(valid_stocks) >= num_stocks:
                            break

            if len(valid_stocks) < num_stocks:
                logger.warning(f"Only {len(valid_stocks)} valid stocks; supplementing with config.tickers")
                fallback_tickers = [t for t in self.config.get("tickers", []) if t not in valid_stocks]
                for ticker in fallback_tickers:
                    if ticker in data:
                        df = data[ticker]
                        if (all(col in df.columns for col in required_columns) and
                            len(df) >= self.config.get("lookback_period", 20) and
                            pd.api.types.is_numeric_dtype(df["close"]) and
                            not df["close"].isna().all()):
                            valid_stocks.append(ticker)
                            candidate_data[ticker] = df
                            if len(valid_stocks) >= num_stocks:
                                break

            if not valid_stocks:
                logger.error("No valid stocks with complete data; returning empty list")
                return []

            logger.info(f"Selected top {num_stocks} valid stocks: {valid_stocks[:num_stocks]}")
            # Update data dictionary to include only valid stocks
            data.clear()
            data.update({ticker: candidate_data[ticker] for ticker in valid_stocks[:num_stocks]})
            return valid_stocks[:num_stocks]
        except Exception as e:
            logger.error(f"Error selecting top stocks: {e}; falling back to config.tickers")
            return self.config.get("tickers", [])[:num_stocks]