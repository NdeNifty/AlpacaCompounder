AlpacaCompounder Trading Bot
Overview
This is a machine learning-based stock trading system designed to run on a computer with an Intel i7 processor and 16GB RAM. It starts with $10,000 capital, selects the top 5 stocks based on a return/volatility score, predicts price movements using configurable ML models (Random Forest, Gradient Boosting, or LSTM), and executes trades via the Alpaca API. The system continuously scans for new opportunities, compounds profits, and implements strict risk management.
Warning: Trading involves significant financial risks, including the potential loss of all capital. Machine learning models may overfit, and past performance does not guarantee future results. This system is for educational purposes only. Always consult a financial advisor before trading.
Folder Structure
AlpacaCompounder/
├── data_cache/         # Cached stock data (CSV files, e.g., SPY.csv)
├── model_cache/        # Trained ML models (.pkl for scikit-learn, .keras for LSTM)
├── logs/               # Log files (trading_bot.log, model_metrics.log)
├── config.yaml         # Configuration file
├── .env                # Environment variables (API keys, not committed)
├── .env.example        # Sample .env file
├── .gitignore          # Git ignore file
├── data_fetcher.py     # Data fetching module (uses yfinance)
├── model_trainer.py    # ML model training (concurrent training for multiple tickers)
├── strategy.py         # Trading signal generation (MLMomentumStrategy)
├── risk_manager.py     # Position sizing and capital management
├── order_manager.py    # Alpaca API order execution
├── utils.py            # Logging and metrics utilities
├── main.py             # Main script for backtest/live trading
└── README.md           # Project documentation

Setup

Install Dependencies:
pip install -r requirements.txt


Configure Alpaca API:

Obtain API keys from Alpaca.
Copy .env.example to .env and add your credentials:cp .env.example .env

Edit .env:ALPACA_API_KEY=your_alpaca_api_key
ALPACA_API_SECRET=your_alpaca_api_secret




Directory Setup:

Ensure data_cache/ and model_cache/ directories exist:mkdir -p data_cache model_cache


To clear corrupted or outdated cache (required for Keras deserialization errors):rm -rf data_cache/ model_cache/
mkdir -p data_cache model_cache




VS Code Configuration:

Install Python extensions: ms-python.python, ms-python.vscode-pylint, ms-python.mypy-type-checker.
Configure Pylint in .vscode/settings.json to allow longer lines (up to 88):{
    "python.linting.pylintEnabled": true,
    "python.linting.pylintArgs": ["--max-line-length=88"],
    "python.linting.enabled": true,
    "python.typing.mypyEnabled": true,
    "python.typing.mypyArgs": ["--ignore-missing-imports"]
}




Run the Bot:

For backtesting:python main.py


For live/paper trading, set mode: "paper" or mode: "live" in config.yaml and run:python main.py





Configuration
All parameters are set in config.yaml. Key settings include:

mode: backtest, paper, or live.
tickers: List of stocks to analyze (e.g., ["SPY", "QQQ", "AAPL"]).
num_top_stocks: Number of stocks to trade (default: 5).
scan_interval_min: Stock scanning interval (default: 15 minutes).
model_types: ML models (random_forest, gradient_boosting, lstm).
parallel_jobs: Number of concurrent model training jobs (default: 4).
technical indicators: RSI, MACD, SMA periods.
signal_threshold: Threshold for buy/sell signals based on predicted price change (default: 0.01).
risk management: Initial capital ($10,000), max risk per trade (2%), stop-loss (5%), take-profit (10%).
data_cache: Stock data stored in data_cache/ (e.g., data_cache/SPY.csv).
model_cache_dir: Models stored in model_cache/ (e.g., model_cache/SPY_lstm.keras).

API credentials are stored in .env to prevent exposure.
Compounding Strategy
Profits are reinvested by updating RiskManager.capital after each trade. Position sizes are calculated dynamically based on the current portfolio value, ensuring compounding while adhering to risk limits (2% max risk per trade, 50% max position size).
Storage

Stock Data: Stored as CSV files in data_cache/ (e.g., data_cache/SPY.csv).
Models: Stored in model_cache/ (.pkl for Random Forest/Gradient Boosting, .keras for LSTM).
Logs: Stored in logs/ (trading_bot.log, model_metrics.log).

Customization

Add Stocks: Update tickers in config.yaml.
Change Models: Modify model_types (e.g., add "lstm").
Adjust Risk: Tune max_risk_per_trade, stop_loss_pct, take_profit_pct.
Extend Features: Add new indicators in strategy.py:MLMomentumStrategy._calculate_indicators.

Performance Metrics
Backtest output includes:

Total trades
Net PnL
Final portfolio value
Win rate
Average daily return
Sharpe ratio
Max drawdown

Sample Output (dummy data):
Total Trades: 18
Net PnL: $245.67
Portfolio: $10245.67
Metrics: {'win_rate': 0.5556, 'avg_daily_return': 0.0034, 'sharpe_ratio': 1.2345, 'max_drawdown': -0.045}

Risks and Limitations

Market Risk: Stock prices are volatile; losses may exceed expectations.
Small Account Risk: A $10,000 account may face liquidity constraints or higher relative commissions.
ML Uncertainty: Models may overfit or fail to predict accurately in changing markets.
yfinance Limits: yfinance may impose rate limits or return inconsistent data. The bot uses batch processing and caching to mitigate this.
Hardware: Optimized for i7/16GB RAM using vectorized operations and parallel training (via parallel_jobs).
Security: Ensure .env is not committed to GitHub. The .gitignore file prevents this.
Model Training: Concurrent LSTM training is CPU-intensive. Clear model_cache/ if deserialization errors occur.

Debugging

Keras Deserialization Errors:
If errors like Could not deserialize 'keras.metrics.mse' occur, clear model_cache/:rm -rf model_cache/
mkdir model_cache


Ensure models are saved in .keras format (configured in model_trainer.py).


Strategy Errors:
If MLMomentumStrategy.generate_signals fails (e.g., Predictions length does not match DataFrame length), verify data alignment:from strategy import MLMomentumStrategy
import pandas as pd
import numpy as np
config = {"signal_threshold": 0.01, "sma_period": 20, "rsi_period": 14}
strategy = MLMomentumStrategy(config)
df = pd.DataFrame({"close": [100] * 20, "open": [99] * 20, "high": [101] * 20, "low": [98] * 20, "volume": [1000] * 20})
predictions = np.array([101] * 20)
signals = strategy.generate_signals(df, predictions, config)
print(signals)




OrderManager Errors:
If OrderManager.simulate_order fails (e.g., name 'np' is not defined), ensure numpy is imported:from order_manager import OrderManager
import numpy as np
config = {"mode": "backtest", "stop_loss_pct": 0.05, "take_profit_pct": 0.10}
order_manager = OrderManager(config)
print(order_manager.simulate_order("TSLA", 1, 250.0, 1000.0))




RiskManager Errors:
If RiskManager.calculate_position_size fails, verify the method:from risk_manager import RiskManager
config = {"initial_capital": 10000.0, "max_risk_per_trade": 0.02, "stop_loss_pct": 0.05}
risk_manager = RiskManager(config)
print(risk_manager.calculate_position_size(10000.0, 100.0))




Log Retention:
Log retention is set to 50 MB with 7 days retention in main.py:logger.add(os.path.join(log_dir, "trading_bot.log"), rotation="50 MB", retention="7 days")





Extending the System

New Models: Add to model_trainer.py (e.g., XGBoost, SVM).
Indicators: Extend strategy.py:MLMomentumStrategy._calculate_indicators (e.g., Bollinger Bands).
Real-Time Data: Replace yfinance with Alpaca data streams for live trading.
Rate Limiting: Add a throttle decorator in utils.py for yfinance requests.

Notes

The train_models_concurrent method in model_trainer.py is synchronous, using ThreadPoolExecutor for parallelism. Do not use await when calling it in main.py.
If Keras deserialization errors occur (e.g., Could not deserialize 'keras.metrics.mse'), clear model_cache/ to force retraining:rm -rf model_cache/
mkdir model_cache


The MLMomentumStrategy.generate_signals method requires a config parameter and expects predictions as a NumPy array.
The OrderManager.simulate_order method simulates trades for backtesting and requires ticker, signal, price, and position_size parameters.
The RiskManager.calculate_position_size method calculates shares based on risk parameters.

