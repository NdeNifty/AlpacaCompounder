#!/usr/bin/env python3
"""
Main entry point for Alpaca Trading Bot, replicating OANDA's compounder.
"""
import asyncio
import logging
from datetime import datetime
from typing import Dict, Any
import yaml
import os
from dotenv import load_dotenv  # Added for environment variables
from loguru import logger
import pandas as pd

from data_fetcher import DataFetcher
from strategy import MLMomentumStrategy
from model_trainer import ModelTrainer
from risk_manager import RiskManager
from order_manager import OrderManager
from utils import setup_logging


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """
    Load config with environment variables for sensitive data.

    Loads api_key and api_secret from .env, other params from config.yaml.

    Args:
        config_path (str): Path to config.yaml.

    Returns:
        Dict[str, Any]: Configuration dictionary.

    Raises:
        FileNotFoundError: If config.yaml or .env is missing.
        ValueError: If config.yaml is empty/malformed or env vars are missing.
    """
    # Load environment variables
    load_dotenv()
    api_key = os.getenv("ALPACA_API_KEY")
    api_secret = os.getenv("ALPACA_API_SECRET")
    if not api_key or not api_secret:
        raise ValueError("Missing ALPACA_API_KEY or ALPACA_API_SECRET in .env file.")

    try:
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file '{config_path}' not found. Please create it from config.example.yaml.")
        if os.path.getsize(config_path) == 0:
            raise ValueError(f"Config file '{config_path}' is empty. Please populate it with contents from config.example.yaml.")

        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        if config is None:
            raise ValueError(f"Failed to parse {config_path}: File is empty or malformed. Ensure it matches config.example.yaml.")
        
        # Add environment variables to config
        config["api_key"] = api_key
        config["api_secret"] = api_secret
        logger.info("Config loaded successfully.")
        return config
    except FileNotFoundError as e:
        logger.error(str(e))
        raise
    except yaml.YAMLError as e:
        logger.error(f"Invalid YAML in {config_path}: {e}. Check syntax against config.example.yaml.")
        raise
    except Exception as e:
        logger.error(f"Unexpected error loading {config_path}: {e}")
        raise


async def run_backtest(config: Dict[str, Any]) -> Dict[str, Any]:
    """Run backtest over historical data."""
    logger.info("Starting backtest.")
    fetcher = DataFetcher(config)
    trainer = ModelTrainer(config)
    strategy = MLMomentumStrategy(config["lookback_period"], config["prediction_threshold"])
    risk_mgr = RiskManager(config)
    results = {"trades": [], "pnl": 0.0, "portfolio_value": config["initial_capital"]}

    tickers = await fetcher.get_tickers()
    data = await fetcher.get_historical_data(tickers)
    top_tickers = await fetcher.select_top_stocks(data, config["max_trading_stocks"])

    models = trainer.train_models_concurrent(data, top_tickers)
    logger.info(f"Trained models for {len(models)} stocks.")

    for ticker in top_tickers:
        df = data.get(ticker, pd.DataFrame())
        if df.empty:
            continue
        signals = strategy.generate_signals(df, models.get(ticker))
        for timestamp, signal in signals.items():
            if signal["action"] == "buy":
                size = risk_mgr.calculate_position_size(ticker, signal["price"], "entry")
                trade = await risk_mgr.simulate_trade(ticker, signal["action"], size, signal["price"])
                results["trades"].append(trade)
                results["pnl"] += trade["pnl"]
                results["portfolio_value"] += trade["pnl"]
                logger.info(f"Simulated {signal['action']} {size} shares of {ticker} at {signal['price']}")

    logger.info(f"Backtest complete. PnL: ${results['pnl']:.2f}, Portfolio: ${results['portfolio_value']:.2f}")
    return results


async def run_live(config: Dict[str, Any]) -> None:
    """Run live trading with continuous scanning."""
    logger.info("Starting live trading.")
    fetcher = DataFetcher(config)
    trainer = ModelTrainer(config)
    strategy = MLMomentumStrategy(config["lookback_period"], config["prediction_threshold"])
    risk_mgr = RiskManager(config)
    order_mgr = OrderManager(config)

    last_train = datetime.now()
    last_scan = datetime.now()
    current_tickers = []
    models = {}

    while True:
        try:
            if (datetime.now() - last_scan).seconds >= config["scan_interval"]:
                data = await fetcher.get_historical_data(await fetcher.get_tickers())
                current_tickers = await fetcher.select_top_stocks(data, config["max_trading_stocks"])
                last_scan = datetime.now()
                logger.info(f"Selected top {len(current_tickers)}: {current_tickers}")

            if (datetime.now() - last_train).days >= config["retrain_interval"] or not models:
                data = await fetcher.get_historical_data(current_tickers)
                models = trainer.train_models_concurrent(data, current_tickers)
                last_train = datetime.now()
                logger.info(f"Retrained models for {len(models)} stocks.")

            data = await fetcher.get_historical_data(current_tickers)
            for ticker in current_tickers:
                df = data.get(ticker, pd.DataFrame())
                if len(df) < config["lookback_period"]:
                    continue
                signals = strategy.generate_signals(df.tail(config["lookback_period"]), models.get(ticker))
                latest_signal = list(signals.values())[-1] if signals else None
                if latest_signal and latest_signal["action"] != "hold":
                    size = risk_mgr.calculate_position_size(ticker, latest_signal["price"], "entry")
                    order = await order_mgr.place_order(ticker, latest_signal["action"], size)
                    if order:
                        await risk_mgr.place_stop_loss(ticker, order["id"], latest_signal["price"])
                        logger.info(f"Placed {latest_signal['action']} order for {ticker}: {order}")
        except Exception as e:
            logger.error(f"Live loop error: {e}")
            await asyncio.sleep(60)

        await asyncio.sleep(config["scan_interval"])


async def main():
    """Main runner."""
    try:
        config = load_config()
    except Exception as e:
        logger.error(f"Failed to load configuration: {e}")
        return

    setup_logging(config["log_level"], config["log_file"])
    config["mode"] = config.get("mode", "backtest")

    if config["mode"] == "backtest":
        results = await run_backtest(config)
        print(f"Sample Output:\nTotal Trades: {len(results['trades'])}\nNet PnL: ${results['pnl']:.2f}\nPortfolio: ${results['portfolio_value']:.2f}")
    elif config["mode"] == "live":
        await run_live(config)
    else:
        logger.error(f"Unknown mode: {config['mode']}")


if __name__ == "__main__":
    asyncio.run(main())