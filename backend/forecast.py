"""Forecast a stock's next close. Used by the CLI (main.py) and the API (routes.py)."""
from json import JSONDecodeError
from statistics import fmean
from urllib.parse import quote

import yfinance as yf
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from yfinance.exceptions import YFDataException, YFRateLimitError, YFTickerMissingError

from schemas import HistoryPoint, PredictResponse

FEATURES = ["Close", "Volume", "Moving_Average", "Volatility"]
MIN_DAYS = 60

# Raised when Yahoo limits requests, is down, can't be reached, or sends a reply yfinance can't read
YAHOO_ERRORS = (YFRateLimitError, YFDataException, OSError, JSONDecodeError, LookupError, TypeError)

# By default yfinance hides these and returns no rows, which looks like an unknown ticker
yf.config.debug.hide_exceptions = False


class TickerError(Exception):
    """This ticker can't be forecast."""


class YahooUnavailableError(Exception):
    """Yahoo is down, unreachable or limiting requests."""

    def __init__(self):
        super().__init__("Yahoo Finance isn't responding. Try again in a few minutes.")


def forecast(ticker: str) -> PredictResponse:
    """Train on the last 365 trading days and forecast the next close."""
    ticker = ticker.strip().upper()
    try:
        # yfinance puts the ticker in a URL as it is, so escape characters like the slash in BTC/USD
        prices = yf.Ticker(quote(ticker, safe="^=&")).history(period="365d")
    except YAHOO_ERRORS as err:
        raise YahooUnavailableError() from err
    except (YFTickerMissingError, ValueError) as err:  # ValueError: empty or malformed ticker
        raise TickerError(f"No price data for '{ticker}'") from err

    prices["Moving_Average"] = prices["Close"].rolling(window=20).mean()
    prices["Volatility"] = prices["Close"].rolling(window=20).std()
    days = prices.dropna()
    if len(days) < MIN_DAYS:
        raise TickerError(f"Not enough price history for '{ticker}': {len(days)} usable days, need {MIN_DAYS}")

    # Pair each day with the next day's close. The newest day has none yet, so it's the one to forecast from.
    closes = days["Close"]
    X, newest_day = days[FEATURES].iloc[:-1], days[FEATURES].iloc[[-1]]
    y = closes.shift(-1).iloc[:-1]

    # Test on days the model hasn't seen, next to always guessing "no change" (a return of 0)
    model = make_pipeline(StandardScaler(), LinearRegression())
    mse, rmse, no_change_rmse = [], [], []
    for train_idx, test_idx in TimeSeriesSplit().split(X):
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        close_t = closes.iloc[test_idx]
        true_return = y.iloc[test_idx] / close_t - 1
        predicted_return = model.predict(X.iloc[test_idx]) / close_t - 1
        mse.append(mean_squared_error(true_return, predicted_return))
        rmse.append(root_mean_squared_error(true_return, predicted_return))
        no_change_rmse.append(root_mean_squared_error(true_return, [0] * len(true_return)))

    model.fit(X, y)
    predicted_price = float(model.predict(newest_day)[0])
    last_close = float(closes.iloc[-1])
    change = predicted_price - last_close

    return PredictResponse(
        ticker=ticker,
        last_close=round(last_close, 2),
        predicted_price=round(predicted_price, 2),
        change=round(change, 2),
        return_pct=round(change / last_close * 100, 4),
        mse=fmean(mse),
        rmse=fmean(rmse),
        no_change_rmse=fmean(no_change_rmse),
        history=[
            HistoryPoint(date=str(day.date()), close=round(float(close), 2))
            for day, close in prices["Close"].dropna().tail(90).items()
        ],
    )
