"""
Main script for running the AlpacaCompounder trading bot in backtest or paper/live mode.
"""
import asyncio
from typing import Dict, List
import pandas as pd
import yaml
from loguru import logger
from data_fetcher import DataFetcher
from model_trainer import ModelTrainer
from strategy import MLMomentumStrategy as Strategy
from risk_manager import RiskManager
from order_manager import OrderManager
from portfolio_manager import PortfolioManager
import os
from alpaca.trading.client import TradingClient
from datetime import datetime, timedelta
from dotenv import load_dotenv

async def run_backtest(config: Dict) -> Dict:
    """
    Run a backtest simulation for the trading bot.

    Args:
        config (Dict): Configuration dictionary with bot settings.

    Returns:
        Dict: Backtest results (trades, PnL, metrics).
    """
    try:
        logger.info("Starting backtest")
        data_fetcher = DataFetcher(config)
        model_trainer = ModelTrainer(config)
        strategy = Strategy(config)
        risk_manager = RiskManager(config)
        order_manager = OrderManager(config)

        tickers = await data_fetcher.get_tickers()
        if not tickers:
            logger.error("No tickers available; aborting backtest")
            return {"trades": 0, "pnl": 0.0, "portfolio_value": config.get("initial_capital", 10000.0), "metrics": {}}

        data = await data_fetcher.get_historical_data(tickers)
        if not data:
            logger.error("No data fetched; aborting backtest")
            return {"trades": 0, "pnl": 0.0, "portfolio_value": config.get("initial_capital", 10000.0), "metrics": {}}

        top_tickers = data_fetcher.select_top_stocks(data)
        if not top_tickers:
            logger.error("No stocks selected; aborting backtest")
            return {"trades": 0, "pnl": 0.0, "portfolio_value": config.get("initial_capital", 10000.0), "metrics": {}}

        models = await model_trainer.train_models_concurrent(data, top_tickers)
        if not any(models[ticker] for ticker in models):
            logger.error("No models trained; aborting backtest")
            return {"trades": 0, "pnl": 0.0, "portfolio_value": config.get("initial_capital", 10000.0), "metrics": {}}

        portfolio_value = config.get("initial_capital", 10000.0)
        trades = []
        total_pnl = 0.0
        portfolio_values = [portfolio_value]

        for ticker in top_tickers:
            df = data.get(ticker)
            if df is None or df.empty:
                logger.warning(f"No data for {ticker}; skipping")
                continue

            for model_type in config.get("model_types", ["random_forest"]):
                predictions = await model_trainer.predict(df, ticker, model_type)
                if predictions is None:
                    logger.warning(f"No predictions for {ticker} ({model_type}); skipping")
                    continue

                try:
                    signals = strategy.generate_signals(df, predictions, config)
                    if signals is None or not isinstance(signals, pd.DataFrame) or signals.empty:
                        logger.warning(f"No valid signals for {ticker} ({model_type}); skipping")
                        continue
                except Exception as e:
                    logger.error(f"Error generating signals for {ticker} ({model_type}): {e}")
                    continue

                for _, signal in signals.iterrows():
                    if signal["signal"] == 0:
                        logger.debug(f"Skipping invalid signal for {ticker}: {signal['signal']}")
                        continue

                    position_size = risk_manager.calculate_position_size(portfolio_value, signal["price"])
                    if position_size <= 0:
                        continue

                    order = order_manager.simulate_order(ticker, signal["signal"], signal["price"], position_size)
                    if order:
                        trades.append(order)
                        trade_pnl = order["pnl"]
                        total_pnl += trade_pnl
                        portfolio_value += trade_pnl
                        portfolio_values.append(portfolio_value)
                        logger.debug(f"Trade executed for {ticker}: signal={signal['signal']}, price={signal['price']}, pnl={trade_pnl}")

        def calculate_max_drawdown(portfolio_values: List[float]) -> float:
            """Calculate maximum drawdown from portfolio values."""
            peak = portfolio_values[0]
            max_dd = 0.0
            for value in portfolio_values:
                if value > peak:
                    peak = value
                dd = (peak - value) / peak
                max_dd = max(max_dd, dd)
            return max_dd

        metrics = {
            "win_rate": float(sum(1 for trade in trades if trade["pnl"] > 0) / len(trades) if trades else 0.0),
            "avg_daily_return": float(total_pnl / config.get("simulation_days", 252)),
            "sharpe_ratio": float((total_pnl / portfolio_value) / 0.1 if portfolio_value > 0 else 0.0),
            "max_drawdown": float(calculate_max_drawdown(portfolio_values))
        }

        results = {
            "trades": len(trades),
            "pnl": float(total_pnl),
            "portfolio_value": float(portfolio_value),
            "metrics": metrics
        }
        logger.info(f"Backtest completed: {results}")
        return results
    except Exception as e:
        logger.error(f"Error in backtest: {e}")
        return {"trades": 0, "pnl": 0.0, "portfolio_value": config.get("initial_capital", 10000.0), "metrics": {}}

async def run_live(config: Dict) -> None:
    """
    Run the bot in paper or live trading mode using Alpaca API for trades.

    Args:
        config (Dict): Configuration dictionary with bot settings.
    """
    try:
        mode = config.get("mode", "paper")
        logger.info(f"Starting {mode} trading")

        # Load environment variables
        load_dotenv()
        api_key = os.getenv("ALPACA_API_KEY")
        secret_key = os.getenv("ALPACA_API_SECRET")
        if not api_key or not secret_key:
            logger.error("ALPACA_API_KEY or ALPACA_API_SECRET not found in .env")
            return

        # Initialize Alpaca API
        api_url = config.get("live_url" if mode == "live" else "base_url")
        try:
            api = TradingClient(api_key=api_key, secret_key=secret_key, paper=(mode == "paper"), url_override=api_url)
            logger.info(f"TradingClient initialized for {mode} mode")
        except Exception as e:
            logger.error(f"Failed to initialize TradingClient: {e}")
            return

        # Initialize components
        data_fetcher = DataFetcher(config)
        model_trainer = ModelTrainer(config)
        strategy = Strategy(config)
        risk_manager = RiskManager(config)
        order_manager = OrderManager(config)
        portfolio_manager = PortfolioManager(config, api)

        # Get tickers
        tickers = await data_fetcher.get_tickers()
        if not tickers:
            logger.error("No tickers available; exiting")
            return

        # Train models
        data = await data_fetcher.get_historical_data(tickers)
        top_tickers = data_fetcher.select_top_stocks(data)
        models = await model_trainer.train_models_concurrent(data, top_tickers)
        if not any(models[ticker] for ticker in models):
            logger.error("No models trained; exiting")
            return

        portfolio_value = config.get("initial_capital", 10000.0)
        scan_interval = config.get("scan_interval_min", 15) * 60
        trades = []
        total_pnl = 0.0
        portfolio_values = [portfolio_value]

        while True:
            try:
                logger.info("Starting new scan cycle")
                # Update portfolio and order statuses
                portfolio_manager.update_order_status()
                portfolio_summary = portfolio_manager.get_portfolio_summary()
                logger.info(f"Portfolio summary: {portfolio_summary}")

                # Fetch recent data
                end_date = datetime.now()
                start_date = end_date - timedelta(days=2)
                data = await data_fetcher.get_historical_data(
                    top_tickers,
                    start_date=start_date.strftime("%Y-%m-%d"),
                    end_date=end_date.strftime("%Y-%m-%d")
                )

                for ticker in top_tickers:
                    df = data.get(ticker)
                    if df is None or df.empty:
                        logger.warning(f"No data for {ticker}; skipping")
                        continue

                    # Generate predictions
                    for model_type in config.get("model_types", ["random_forest"]):
                        predictions = await model_trainer.predict(df, ticker, model_type)
                        if predictions is None:
                            logger.warning(f"No predictions for {ticker} ({model_type}); skipping")
                            continue

                        # Generate signals
                        signals = strategy.generate_signals(df, predictions, config)
                        if signals is None or signals.empty:
                            logger.warning(f"No valid signals for {ticker} ({model_type}); skipping")
                            continue

                        # Get latest signal and price
                        latest_signal = signals.iloc[-1]
                        current_price = latest_signal["price"]
                        signal = latest_signal["signal"]

                        # Skip invalid signals
                        if signal == 0:
                            logger.debug(f"Skipping invalid signal for {ticker}: {signal}")
                            continue

                        # Calculate position size
                        position_size = risk_manager.calculate_position_size(portfolio_value, current_price)
                        if position_size <= 0:
                            logger.debug(f"Invalid position size for {ticker}: {position_size}")
                            continue

                        # Place trade
                        logger.debug(f"Calling execute_trade for {ticker}: signal={signal}, price={current_price}, position_size={position_size}")
                        order = order_manager.execute_trade(ticker, signal, current_price, position_size, api)
                        if order:
                            order["order_id"] = order.get("order_id", "unknown")
                            portfolio_manager.track_order(order)
                            trades.append(order)
                            trade_pnl = order["pnl"]
                            total_pnl += trade_pnl
                            portfolio_value += trade_pnl
                            portfolio_values.append(portfolio_value)
                            risk_manager.capital = portfolio_value
                            logger.info(f"Trade executed for {ticker}: signal={signal}, price={current_price}, shares={order['shares']}, pnl={trade_pnl}, portfolio_value={portfolio_value}")

                # Log performance
                def calculate_max_drawdown(portfolio_values: List[float]) -> float:
                    """Calculate maximum drawdown from portfolio values."""
                    peak = portfolio_values[0]
                    max_dd = 0.0
                    for value in portfolio_values:
                        if value > peak:
                            peak = value
                        dd = (peak - value) / peak
                        max_dd = max(max_dd, dd)
                    return max_dd

                metrics = {
                    "win_rate": float(sum(1 for trade in portfolio_manager.trades if trade["pnl"] > 0) / len(portfolio_manager.trades) if portfolio_manager.trades else 0.0),
                    "avg_daily_return": float(total_pnl / config.get("simulation_days", 252)),
                    "sharpe_ratio": float((total_pnl / portfolio_value) / 0.1 if portfolio_value > 0 else 0.0),
                    "max_drawdown": float(calculate_max_drawdown(portfolio_values))
                }
                logger.info(f"Current performance: trades={len(trades)}, pnl={total_pnl}, portfolio_value={portfolio_value}, metrics={metrics}")

                await asyncio.sleep(scan_interval)

            except Exception as e:
                logger.error(f"Error in live trading cycle: {e}")
                await asyncio.sleep(scan_interval)

    except Exception as e:
        logger.error(f"Error in {mode} trading: {e}")

def load_config() -> Dict:
    """
    Load configuration from config.yaml.

    Returns:
        Dict: Configuration dictionary.
    """
    try:
        with open("config.yaml", "r") as f:
            config = yaml.safe_load(f)
        logger.info(f"Loaded configuration from config.yaml: mode={config.get('mode', 'paper')}")
        return config
    except Exception as e:
        logger.error(f"Error loading config: {e}")
        return {}

async def main():
    """
    Main entry point for the trading bot.
    """
    load_dotenv()
    config = load_config()
    if not config:
        logger.error("Failed to load config; exiting")
        return

    log_dir = config.get("log_dir", "logs")
    os.makedirs(log_dir, exist_ok=True)
    logger.add(os.path.join(log_dir, "trading_bot.log"), rotation="50 MB", retention="7 days")

    mode = config.get("mode", "backtest")
    logger.info(f"Running in mode: {mode}")
    if mode == "backtest":
        results = await run_backtest(config)
        print(f"Sample Output:\nTotal Trades: {results['trades']}\nNet PnL: ${results['pnl']:.2f}\nPortfolio: ${results['portfolio_value']:.2f}\nMetrics: {results['metrics']}")
    elif mode in ["paper", "live"]:
        await run_live(config)
    else:
        logger.error(f"Invalid mode: {mode}")

if __name__ == "__main__":
    load_dotenv()
    asyncio.run(main())
