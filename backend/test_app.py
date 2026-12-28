"""Test the CLI and the API with fake prices instead of Yahoo's."""
from datetime import timedelta
from json import JSONDecodeError

import numpy as np
import pandas as pd
import pytest
import yfinance as yf
from fastapi.testclient import TestClient
from yfinance.exceptions import YFPricesMissingError, YFRateLimitError

import main
from app import app
from forecast import build_days

api = TestClient(app)

NEW_YORK = "America/New_York"
LAST_DAY = pd.Timestamp("2026-12-22", tz=NEW_YORK)  # a Tuesday
YAHOO_FAILURES = [
    pytest.param(YFRateLimitError(), id="rate limit"),
    pytest.param(ConnectionError("no network"), id="no connection"),
    pytest.param(JSONDecodeError("not JSON", "<html>", 0), id="HTML error page"),
    pytest.param(KeyError("chart"), id="unexpected JSON"),
]


def fake_prices(days: int, daily_move=0.02, last_day=LAST_DAY) -> pd.DataFrame:
    """A random walk shaped like yfinance's table. daily_move is one size, or one per day."""
    steps = np.random.default_rng(seed=1).normal(0, 1, (days, 50)) / np.sqrt(50)
    path = np.cumsum((steps.T * daily_move).T).reshape(days, 50)
    opens = np.concatenate([[0], path[:-1, -1]])
    logs = {
        "Open": opens,
        "High": np.maximum(path.max(axis=1), opens),
        "Low": np.minimum(path.min(axis=1), opens),
        "Close": path[:, -1],
    }
    return 100 * np.exp(pd.DataFrame(logs, index=pd.bdate_range(end=last_day, periods=days)))


class FakeYahoo:
    """Maps each ticker to the prices or earnings dates it returns, or the error it raises."""

    def __init__(self):
        self.prices = {"AAPL": fake_prices(1000), "^VIX": fake_prices(1000)}
        self.earnings = {}
        self.session_end = LAST_DAY + timedelta(hours=16)


@pytest.fixture
def yahoo(monkeypatch):
    fake = FakeYahoo()

    def answer(value):
        if isinstance(value, Exception):
            raise value
        return value

    class FakeTicker:
        def __init__(self, ticker):
            if not ticker:
                raise ValueError("Empty ticker name")
            self.ticker = ticker

        def history(self, period):
            return answer(fake.prices.get(self.ticker, YFPricesMissingError(self.ticker, ""))).copy()

        @property
        def history_metadata(self):
            return {"instrumentType": "EQUITY", "currentTradingPeriod": {"regular": {"end": fake.session_end}}}

        def get_earnings_dates(self, limit):
            times = answer(fake.earnings.get(self.ticker))
            return None if times is None else pd.DataFrame(index=pd.DatetimeIndex(times))

        @property
        def info(self):
            return {"longName": "Test Inc.", "regularMarketPrice": self.history("1d")["Close"].iloc[-1]}

    monkeypatch.setattr(yf, "Ticker", FakeTicker)
    return fake


@pytest.fixture
def run_cli(monkeypatch, capsys):
    """Type the answers into the menu, choose Exit, and return what was printed."""

    def run(*answers: str) -> str:
        replies = iter([*answers, "3"])
        monkeypatch.setattr("builtins.input", lambda prompt: next(replies))
        with pytest.raises(SystemExit):
            main.main()
        return capsys.readouterr().out

    return run


def predict(ticker: str):
    return api.post("/predict", json={"ticker": ticker})


def test_range_fits_how_much_the_stock_moves(yahoo):
    result = predict(" aapl ").json()

    assert (result["ticker"], result["last_close_date"]) == ("AAPL", "2026-12-22")
    assert result["low"] < result["last_close"] < result["high"]
    # Moves of 2% a day stay within 1.645 x 2% = 3.3% on 90% of days
    assert np.log(result["high"] / result["last_close"]) == pytest.approx(0.033, abs=0.004)
    assert result["range_held"] == pytest.approx(0.9, abs=0.03)


def test_range_widens_when_the_stock_gets_jumpy(yahoo):
    moves = np.full(1000, 0.01)
    moves[::100] = moves[-30:] = 0.03
    yahoo.prices["AAPL"] = fake_prices(1000, moves)
    result = predict("AAPL").json()

    assert result["high"] / result["last_close"] - 1 > 0.03
    assert result["range_score"] < result["simple_range_score"] * 1.1


def test_cli_and_api_give_the_same_range(yahoo, run_cli):
    result = predict("AAPL").json()

    assert f"{result['low']:.2f} to {result['high']:.2f}" in run_cli("1", "AAPL")


@pytest.mark.parametrize(
    ("next_report", "should_widen"),
    [
        pytest.param("2026-12-22 16:05", True, id="after the last close"),
        pytest.param("2026-12-23 08:00", True, id="before the next open"),
        pytest.param("2026-12-23 16:05", False, id="after the next close"),
        pytest.param("2026-12-22 08:00", False, id="already priced in"),
    ],
)
def test_range_widens_only_when_the_next_day_reacts_to_earnings(yahoo, next_report, should_widen):
    moves = np.full(1000, 0.01)
    moves[60::60] = 0.05
    yahoo.prices["AAPL"] = fake_prices(1000, moves)
    reaction_days = yahoo.prices["AAPL"].index[60::60]
    past_reports = [day + timedelta(hours=8) for day in reaction_days]
    yahoo.earnings["AAPL"] = [*past_reports, pd.Timestamp(next_report, tz=NEW_YORK)]
    result = predict("AAPL").json()

    assert (result["high"] / result["last_close"] - 1 > 0.05) == should_widen


@pytest.mark.parametrize(("hours_left", "last_close_date"), [(1, "2026-12-21"), (-1, "2026-12-22")])
def test_a_day_still_trading_is_left_out(yahoo, monkeypatch, hours_left, last_close_date):
    now = LAST_DAY + timedelta(hours=16 - hours_left)
    monkeypatch.setattr(pd.Timestamp, "now", lambda tz=None: now.tz_convert(tz), raising=False)

    assert predict("AAPL").json()["last_close_date"] == last_close_date


@pytest.mark.parametrize(("timezone", "vix_day"), [("America/New_York", -1), ("Asia/Tokyo", -2)])
def test_uses_only_a_vix_that_was_known_at_the_close(timezone, vix_day):
    vix = fake_prices(100)["Close"]
    prices = fake_prices(100).tz_localize(None).tz_localize(timezone)
    details = {"currentTradingPeriod": {"regular": {"end": prices.index[-1] + timedelta(hours=16)}}}

    assert build_days(prices, details, None, vix)["Vix"].iloc[-1] == pytest.approx(np.log(vix.iloc[vix_day]))


@pytest.mark.parametrize(("report_times", "warns"), [(None, True), ([LAST_DAY], False)])
def test_warns_when_a_stock_has_no_earnings_dates(yahoo, run_cli, report_times, warns):
    yahoo.earnings["AAPL"] = report_times

    assert (predict("AAPL").json()["warning"] is not None) == warns
    assert ("No earnings dates found" in run_cli("1", "AAPL")) == warns


def test_a_price_that_never_moves(yahoo):
    yahoo.prices["CASH"] = fake_prices(1000, 0.0)
    result = predict("CASH").json()

    assert (result["low"], result["last_close"], result["high"]) == (100, 100, 100)


@pytest.mark.parametrize("ticker", ["", "  ", "UNKNOWN", "JUST_LISTED", "BTC/USD"])
def test_bad_ticker_is_the_callers_error(yahoo, run_cli, ticker):
    yahoo.prices["JUST_LISTED"] = fake_prices(200)
    yahoo.prices["BTC/USD"] = JSONDecodeError("not JSON", "Not Found", 0)  # Yahoo's reply if the slash isn't escaped
    response = predict(ticker)

    assert response.status_code == 400
    assert response.json()["detail"] in run_cli("1", ticker)


@pytest.mark.parametrize("failure", YAHOO_FAILURES)
@pytest.mark.parametrize("source", ["prices", "VIX", "earnings"])
def test_yahoo_failure_does_not_blame_the_ticker(yahoo, run_cli, source, failure):
    if source == "earnings":
        yahoo.earnings["AAPL"] = failure
    else:
        yahoo.prices["AAPL" if source == "prices" else "^VIX"] = failure
    response = predict("AAPL")

    assert response.status_code == 503
    assert response.json()["detail"] in run_cli("1", "AAPL")


@pytest.mark.parametrize("failure", YAHOO_FAILURES)
def test_popular_skips_a_stock_that_fails(yahoo, run_cli, failure):
    yahoo.prices.update({ticker: fake_prices(5) for ticker in main.POPULAR_STOCKS})
    yahoo.prices["MSFT"] = failure
    tickers = [stock["ticker"] for stock in api.get("/popular").json()["stocks"]]

    assert tickers == [ticker for ticker in main.POPULAR_STOCKS if ticker != "MSFT"]
    assert run_cli("2").count("Test Inc.") == len(tickers)


def test_popular_fails_when_every_stock_fails(yahoo):
    yahoo.prices.update({ticker: YFRateLimitError() for ticker in main.POPULAR_STOCKS})

    assert api.get("/popular").status_code == 503
