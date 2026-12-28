"""Forecast the range a stock will close in next. Used by the CLI (main.py) and the API (routes.py)."""
import logging
from datetime import timedelta
from json import JSONDecodeError
from urllib.parse import quote

import numpy as np
import pandas as pd
import yfinance as yf
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)
from pandas.tseries.offsets import CustomBusinessDay
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from yfinance.exceptions import YFDataException, YFRateLimitError, YFTickerMissingError

from schemas import HistoryPoint, PredictResponse

FEATURES = ["Variance_1", "Variance_5", "Variance_22", "Vix", "Earnings_Next"]
CONFIDENCE = 0.9
MIN_DAYS = 250
MIN_VARIANCE = 1e-7  # a move of about 0.03%, so days without any movement don't break the logs

# Raised when Yahoo limits requests, is down, can't be reached, or sends a reply yfinance can't read
YAHOO_ERRORS = (YFRateLimitError, YFDataException, OSError, JSONDecodeError, LookupError, TypeError)

# By default yfinance hides these and returns no rows, which looks like an unknown ticker
yf.config.debug.hide_exceptions = False
# It also logs "may be delisted" for companies without earnings dates
logging.getLogger("yfinance").setLevel(logging.CRITICAL)


class NyseHolidays(AbstractHolidayCalendar):
    """Days the US stock market is closed. pandas only has the federal holidays, which differ."""

    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday("Juneteenth", month=6, day=19, observance=nearest_workday),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25, observance=nearest_workday),
    ]


class TickerError(Exception):
    """This ticker can't be forecast."""


class YahooUnavailableError(Exception):
    """Yahoo is down, unreachable or limiting requests."""

    def __init__(self):
        super().__init__("Yahoo Finance isn't responding. Try again in a few minutes.")


def download(ticker: str) -> tuple[pd.DataFrame, dict, pd.DataFrame | None, pd.Series]:
    """Get 10 years of prices, Yahoo's details about them, the earnings dates and the VIX."""
    try:
        # yfinance puts the ticker in a URL as it is, so escape characters like the slash in BTC/USD
        stock = yf.Ticker(quote(ticker, safe="^=&"))
        prices = stock.history(period="10y")
        details = stock.history_metadata
    except YAHOO_ERRORS as err:
        raise YahooUnavailableError() from err
    except (YFTickerMissingError, ValueError) as err:  # ValueError: empty or malformed ticker
        raise TickerError(f"No price data for '{ticker}'") from err

    # shortcut: yfinance keeps the first earnings reply until the app restarts, clear its cache if the API runs for weeks
    try:
        earnings = stock.get_earnings_dates(limit=60) if details["instrumentType"] == "EQUITY" else None
        vix = yf.Ticker("^VIX").history(period="10y")["Close"]
    except (*YAHOO_ERRORS, YFTickerMissingError, ValueError) as err:
        raise YahooUnavailableError() from err
    return prices, details, earnings, vix


def reacts_to_earnings_next(days: pd.DatetimeIndex, next_day: pd.Timestamp, report_times: pd.DatetimeIndex) -> np.ndarray:
    """Mark each day whose next trading day is the first one to react to an earnings report."""
    after_close = report_times.hour >= 16
    react_from = report_times.normalize() + pd.to_timedelta(after_close.astype(int), unit="D")
    calendar = days.append(pd.DatetimeIndex([next_day]))
    positions = calendar.searchsorted(react_from)
    marks = np.zeros(len(days))
    marks[positions[(positions > 0) & (positions < len(calendar))] - 1] = 1
    return marks


def build_days(prices: pd.DataFrame, details: dict, earnings: pd.DataFrame | None, vix: pd.Series) -> pd.DataFrame:
    """One row per finished trading day: the model's features, and the move and variance of the day after."""
    timezone = prices.index.tz
    prices = prices.set_axis(prices.index.tz_localize(None).normalize())
    prices = prices[(prices[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]

    # Half a day's swing would make the range too narrow, so leave out a day that's still trading
    session_end = pd.Timestamp(details["currentTradingPeriod"]["regular"]["end"])
    session_day = session_end.tz_localize(None).normalize()
    if pd.Timestamp.now(tz="UTC") < session_end:
        prices = prices[prices.index < session_day]
    if prices.empty:
        return pd.DataFrame(columns=["Close", "Move", *FEATURES])

    # A day's variance is its jump from the last close plus its swing while trading (Garman-Klass)
    move = np.log(prices["Close"]).diff()
    overnight = np.log(prices["Open"] / prices["Close"].shift())
    swing = 0.5 * np.log(prices["High"] / prices["Low"]) ** 2
    swing -= (2 * np.log(2) - 1) * np.log(prices["Close"] / prices["Open"]) ** 2
    variance = overnight**2 + swing.clip(lower=MIN_VARIANCE)

    days = pd.DataFrame({"Close": prices["Close"], "Simple_Size": move.rolling(20).std().clip(lower=MIN_VARIANCE**0.5)})
    for window in (1, 5, 22):
        days[f"Variance_{window}"] = np.log(variance.rolling(window).mean())

    # Outside the Americas markets close before the VIX does, so only the day before is known
    vix = vix.set_axis(vix.index.tz_localize(None).normalize())
    if not str(timezone).startswith("America"):
        vix = vix.set_axis(vix.index + timedelta(days=1))
    days["Vix"] = np.log(vix.reindex(days.index, method="ffill"))

    # shortcut: only US holidays are known, add other exchanges' calendars if their stocks join the daily job
    newest_day = days.index[-1]
    next_day = session_day if session_day > newest_day else newest_day + pd.offsets.BDay()
    if str(timezone) == "America/New_York":
        next_day = CustomBusinessDay(calendar=NyseHolidays()).rollforward(next_day)
    days["Earnings_Next"] = 0.0
    if earnings is not None:
        report_times = earnings.index.tz_convert(timezone).tz_localize(None)
        days["Earnings_Next"] = reacts_to_earnings_next(days.index, next_day, report_times)

    days["Next_Move"] = move.shift(-1)
    days["Next_Variance"] = np.log(variance).shift(-1)
    return days.dropna(subset=["Simple_Size", *FEATURES])


def fit_multiplier(past_size: np.ndarray, past_moves: pd.Series) -> float:
    """How many times its predicted size a move can be and still be among the closest 90%."""
    return np.quantile(past_moves.abs() / past_size, CONFIDENCE)


def predict_width(past: pd.DataFrame, days: pd.DataFrame) -> np.ndarray:
    """Train on past days, then predict how far from the last close the range reaches."""
    model = make_pipeline(StandardScaler(), LinearRegression()).fit(past[FEATURES], past["Next_Variance"])
    past_size = np.exp(model.predict(past[FEATURES]) / 2)
    return fit_multiplier(past_size, past["Next_Move"]) * np.exp(model.predict(days[FEATURES]) / 2)


def predict_simple_width(past: pd.DataFrame, days: pd.DataFrame) -> pd.Series:
    """The range to beat, based only on how much the last 20 days moved."""
    return fit_multiplier(past["Simple_Size"], past["Next_Move"]) * days["Simple_Size"]


def range_scores(moves: pd.Series, width: np.ndarray) -> pd.Series:
    """Interval score in percent, lower is better: the range's width plus a penalty for moves outside it."""
    outside = (moves.abs() - width).clip(lower=0)
    return 100 * (2 * width + 2 / (1 - CONFIDENCE) * outside)


def forecast(ticker: str) -> PredictResponse:
    """Forecast the range the next close should fall in on 9 days out of 10."""
    ticker = ticker.strip().upper()
    prices, details, earnings, vix = download(ticker)
    days = build_days(prices, details, earnings, vix)
    if len(days) < MIN_DAYS:
        raise TickerError(f"Not enough price history for '{ticker}': {len(days)} usable days, need {MIN_DAYS}")

    # The newest day has no next day yet, so it's the one to forecast from
    past, newest = days.iloc[:-1], days.iloc[[-1]]

    # Test on days the model hasn't seen, next to a simple range based on the last 20 days
    held, scores, simple_scores = [], [], []
    for train_idx, test_idx in TimeSeriesSplit().split(past):
        train, test = past.iloc[train_idx], past.iloc[test_idx]
        width = predict_width(train, test)
        held.extend(test["Next_Move"].abs() <= width)
        scores.extend(range_scores(test["Next_Move"], width))
        simple_scores.extend(range_scores(test["Next_Move"], predict_simple_width(train, test)))

    # yfinance also returns no dates when the earnings page is broken, so say it instead of failing
    warning = None
    if details["instrumentType"] == "EQUITY" and earnings is None:
        warning = "No earnings dates found, so the range may be too narrow around earnings reports."

    last_close = float(newest["Close"].iloc[0])
    width = float(predict_width(past, newest)[0])
    return PredictResponse(
        ticker=ticker,
        last_close=round(last_close, 4),
        last_close_date=str(newest.index[0].date()),
        low=round(last_close * np.exp(-width), 4),
        high=round(last_close * np.exp(width), 4),
        range_held=np.mean(held),
        range_score=np.mean(scores),
        simple_range_score=np.mean(simple_scores),
        warning=warning,
        history=[
            HistoryPoint(date=str(day.date()), close=round(float(close), 4))
            for day, close in days["Close"].tail(90).items()
        ],
    )
