"""Test the CLI and the API with fake prices instead of Yahoo's."""
from json import JSONDecodeError

import numpy as np
import pandas as pd
import pytest
import yfinance as yf
from fastapi.testclient import TestClient
from yfinance.exceptions import YFPricesMissingError, YFRateLimitError

import main
from app import app

api = TestClient(app)

YAHOO_FAILURES = [
    pytest.param(YFRateLimitError(), id="rate limit"),
    pytest.param(ConnectionError("no network"), id="no connection"),
    pytest.param(JSONDecodeError("not JSON", "<html>", 0), id="HTML error page"),
    pytest.param(KeyError("chart"), id="unexpected JSON"),
]


def price_table(closes) -> pd.DataFrame:
    """Shape a list of closes like the table yfinance returns."""
    dates = pd.bdate_range(end="2026-12-24", periods=len(closes), tz="America/New_York")
    return pd.DataFrame({"Close": closes, "Volume": 1_000_000}, index=dates)


def random_walk(days: int) -> pd.DataFrame:
    daily_returns = np.random.default_rng(seed=1).normal(0, 0.02, days)
    return price_table(100 * np.cumprod(1 + daily_returns))


@pytest.fixture
def yahoo(monkeypatch):
    """Fake Yahoo. Maps each ticker to the prices it returns or the error it raises."""
    answers = {"AAPL": random_walk(365)}

    class FakeTicker:
        def __init__(self, ticker):
            if not ticker:
                raise ValueError("Empty ticker name")
            self.answer = answers.get(ticker, YFPricesMissingError(ticker, ""))

        def history(self, period):
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer.copy()

        @property
        def info(self):
            return {"longName": "Test Inc.", "regularMarketPrice": self.history("1d")["Close"].iloc[-1]}

    monkeypatch.setattr(yf, "Ticker", FakeTicker)
    return answers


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


def test_change_is_measured_from_the_last_close(yahoo):
    result = predict("AAPL").json()
    last_close = result["history"][-1]["close"]

    assert result["change"] == pytest.approx(result["predicted_price"] - last_close, abs=0.011)
    assert result["return_pct"] == pytest.approx(result["change"] / last_close * 100, abs=0.011)


def test_cli_and_api_give_the_same_forecast(yahoo, run_cli):
    predicted_price = predict("AAPL").json()["predicted_price"]

    assert f"Predicted Price: {predicted_price:.2f}" in run_cli("1", "AAPL")


def test_forecast_is_for_the_day_after_the_newest_close(yahoo):
    yahoo["LINE"] = price_table([100 + day for day in range(365)])  # gains $1 a day, so the next close is 465
    result = predict(" line ").json()

    assert (result["ticker"], result["last_close"], result["predicted_price"]) == ("LINE", 464, 465)


def test_no_change_error_is_the_size_of_the_daily_moves(yahoo):
    yahoo["ZIGZAG"] = price_table(100 * np.cumprod([1.01, 0.99] * 180))

    assert predict("ZIGZAG").json()["no_change_rmse"] == pytest.approx(0.01)


@pytest.mark.parametrize("ticker", ["", "  ", "UNKNOWN", "JUST_LISTED", "BTC/USD"])
def test_bad_ticker_is_the_callers_error(yahoo, run_cli, ticker):
    yahoo["JUST_LISTED"] = random_walk(40)
    yahoo["BTC/USD"] = JSONDecodeError("not JSON", "Not Found", 0)  # Yahoo's reply if the slash isn't escaped
    response = predict(ticker)

    assert response.status_code == 400
    assert response.json()["detail"] in run_cli("1", ticker)


@pytest.mark.parametrize("failure", YAHOO_FAILURES)
def test_yahoo_failure_does_not_blame_the_ticker(yahoo, run_cli, failure):
    yahoo["AAPL"] = failure
    response = predict("AAPL")

    assert response.status_code == 503
    assert response.json()["detail"] in run_cli("1", "AAPL")


@pytest.mark.parametrize("failure", YAHOO_FAILURES)
def test_popular_skips_a_stock_that_fails(yahoo, run_cli, failure):
    yahoo.update({ticker: random_walk(5) for ticker in main.POPULAR_STOCKS})
    yahoo["MSFT"] = failure
    tickers = [stock["ticker"] for stock in api.get("/popular").json()["stocks"]]

    assert tickers == [ticker for ticker in main.POPULAR_STOCKS if ticker != "MSFT"]
    assert run_cli("2").count("Test Inc.") == len(tickers)


def test_popular_fails_when_every_stock_fails(yahoo):
    yahoo.update({ticker: YFRateLimitError() for ticker in main.POPULAR_STOCKS})

    assert api.get("/popular").status_code == 503
