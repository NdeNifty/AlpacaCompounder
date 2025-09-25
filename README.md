# Alpaca Trading Bot

A scalable, config-driven trading system using Alpaca APIs, mirroring an OANDA-based system.

## Features
- **Stock Selection:** Fetches all tradable US equities (~11,000) via Alpaca Trading API.
- **Data Analysis:** Retrieves historical bars, computes indicators (e.g., SMA, RSI).
- **Model Training:** Trains ML models (e.g., linear regression遵

System: regression) for price prediction.
- **Trading Execution:** Places market/limit orders with stop-loss/take-profit.
- **Scalability:** Handles 100+ stocks via batching.
- **Risk Management:** Configurable position sizing, stops.
- **Logging:** Structured logs with Request-IDs.

## Setup
1. Sign up at [alpaca.markets](https://alpaca.markets/). Get API keys (Paper > API Keys).
2. Install dependencies: `pip install -r requirements.txt`.
3. Copy `config.example.yaml` to `config.yaml`, add keys.
4. Run: `python main.py`.

## Usage Examples
- **Backtest:** Set `tickers: ["AAPL", "GOOGL"]`, `mode: backtest`.
- **All Stocks:** Set `tickers: ["all"]`, `max_tickers: 100`.
- **Live Trading:** Set `mode: live`, `timeframe: 1Min`.
- **Train Model:** Set `strategy_type: ml_momentum`.

## Extending
- Add strategies in `strategy.py` (subclass `BaseStrategy`).
- Customize models in `model_trainer.py` (e.g., add features).
- Use Redis for state in production.
- Extend `data_fetcher.py` for real-time streams.

## Warnings
- **Risks:** Trading is high-risk. Use paper mode for testing. Monitor for API errors, slippage, or regulatory changes.
- **Alpaca:** Live trading requires funding. Fees may apply.
- **Not Advice:** For educational use only. Test thoroughly.

## Non-Obvious Decisions
- **Model Training:** Uses scikit-learn for simplicity; extend to TensorFlow for complex models.
- **Batching:** Limits API calls to 200/min via `asyncio-throttle`.
- **Config-Driven:** All parameters in `config.yaml` for flexibility.