"""
Main script for running the AlpacaCompounder trading bot in backtest or live mode.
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
import os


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
        # Initialize components
        data_fetcher = DataFetcher(config)
        model_trainer = ModelTrainer(config)
        strategy = Strategy(config)
        risk_manager = RiskManager(config)
        order_manager = OrderManager(config)

        # Fetch tickers and historical data
        tickers = await data_fetcher.get_tickers()
        if not tickers:
            logger.error("No tickers available; aborting backtest")
            return {"trades": 0, "pnl": 0.0, "portfolio_value": config.get("initial_capital", 10000.0), "metrics": {}}

        data = await data_fetcher.get_historical_data(tickers)
        if not data:
            logger.error("No data fetched; aborting backtest")
            return {"trades": 0, "pnl": 0.0, "portfolio_value": config.get("initial_capital", 10000.0), "metrics": {}}

        # Select top stocks
        top_tickers = data_fetcher.select_top_stocks(data)
        if not top_tickers:
            logger.error("No stocks selected; aborting backtest")
            return {"trades": 0, "pnl": 0.0, "portfolio_value": config.get("initial_capital", 10000.0), "metrics": {}}

        # Train models (synchronous call)
        models = model_trainer.train_models_concurrent(data, top_tickers)
        if not any(models[ticker] for ticker in models):
            logger.error("No models trained; aborting backtest")
            return {"trades": 0, "pnl": 0.0, "portfolio_value": config.get("initial_capital", 10000.0), "metrics": {}}

        # Simulate trading
        portfolio_value = config.get("initial_capital", 10000.0)
        trades = []
        total_pnl = 0.0

        for ticker in top_tickers:
            df = data.get(ticker)
            if df is None or df.empty:
                logger.warning(f"No data for {ticker}; skipping")
                continue

            # Generate predictions
            for model_type in config.get("model_types", ["random_forest"]):
                predictions = model_trainer.predict(df, ticker, model_type)
                if predictions is None:
                    logger.warning(f"No predictions for {ticker} ({model_type}); skipping")
                    continue

                # Generate signals
                try:
                    signals = strategy.generate_signals(df, predictions, config)
                    if signals is None or not isinstance(signals, pd.DataFrame) or signals.empty:
                        logger.warning(f"No valid signals for {ticker} ({model_type}); skipping")
                        continue
                except Exception as e:
                    logger.error(f"Error generating signals for {ticker} ({model_type}): {e}")
                    continue

                # Simulate trades
                for _, signal in signals.iterrows():
                    position_size = risk_manager.calculate_position_size(portfolio_value, signal["price"])
                    if position_size <= 0:
                        continue

                    order = order_manager.simulate_order(ticker, signal["signal"], signal["price"], position_size)
                    if order:
                        trades.append(order)
                        trade_pnl = order["pnl"]
                        total_pnl += trade_pnl
                        portfolio_value += trade_pnl
                        logger.debug(f"Trade executed for {ticker}: signal={signal['signal']}, price={signal['price']}, pnl={trade_pnl}")

        # Calculate metrics
        metrics = {
            "win_rate": sum(1 for trade in trades if trade["pnl"] > 0) / len(trades) if trades else 0.0,
            "avg_daily_return": total_pnl / config.get("simulation_days", 252),
            "sharpe_ratio": (total_pnl / portfolio_value) / 0.1 if portfolio_value > 0 else 0.0,
            "max_drawdown": 0.0  # Simplified; implement actual drawdown calculation
        }

        results = {
            "trades": len(trades),
            "pnl": total_pnl,
            "portfolio_value": portfolio_value,
            "metrics": metrics
        }
        logger.info(f"Backtest completed: {results}")
        return results
    except Exception as e:
        logger.error(f"Error in backtest: {e}")
        return {"trades": 0, "pnl": 0.0, "portfolio_value": config.get("initial_capital", 10000.0), "metrics": {}}

async def run_live(config: Dict) -> None:
    """
    Run the bot in live or paper trading mode.

    Args:
        config (Dict): Configuration dictionary with bot settings.
    """
    logger.info(f"Starting {config.get('mode', 'live')} trading")
    # Implement live trading logic (placeholder)
    pass

def load_config() -> Dict:
    """
    Load configuration from config.yaml.

    Returns:
        Dict: Configuration dictionary.
    """
    try:
        with open("config.yaml", "r") as f:
            config = yaml.safe_load(f)
        logger.info("Loaded configuration from config.yaml")
        return config
    except Exception as e:
        logger.error(f"Error loading config: {e}")
        return {}

async def main():
    """
    Main entry point for the trading bot.
    """
    config = load_config()
    if not config:
        logger.error("Failed to load config; exiting")
        return

    # Configure logging
    log_dir = config.get("log_dir", "logs")
    if not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)
    logger.add(os.path.join(log_dir, "trading_bot.log"), rotation="50 MB", retention="7 days")

    mode = config.get("mode", "backtest")
    if mode == "backtest":
        results = await run_backtest(config)
        print(f"Sample Output:\nTotal Trades: {results['trades']}\nNet PnL: ${results['pnl']:.2f}\nPortfolio: ${results['portfolio_value']:.2f}\nMetrics: {results['metrics']}")
    elif mode in ["paper", "live"]:
        await run_live(config)
    else:
        logger.error(f"Invalid mode: {mode}")

if __name__ == "__main__":
    asyncio.run(main())