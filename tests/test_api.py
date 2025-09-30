# test_api.py
from alpaca.trading.client import TradingClient
from dotenv import load_dotenv
import os
load_dotenv()
api = TradingClient(
    api_key=os.getenv("ALPACA_API_KEY"),
    secret_key=os.getenv("ALPACA_API_SECRET"),
    paper=True,
    url_override="https://paper-api.alpaca.markets"
)
try:
    account = api.get_account()
    print(f"Account: {account.account_number}, Buying Power: {account.buying_power}")
except Exception as e:
    print(f"Error: {e}")