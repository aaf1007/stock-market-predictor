"""Test the CLI, the API and the daily job with fake prices instead of Yahoo's."""
import csv
from datetime import timedelta
from json import JSONDecodeError

import numpy as np
import pandas as pd
import pytest
import yfinance as yf
from fastapi.testclient import TestClient
from yfinance.exceptions import YFPricesMissingError, YFRateLimitError

import daily
import main
from app import app
from forecast import NyseHolidays, build_days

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
            session = {"start": fake.session_end - timedelta(hours=6.5), "end": fake.session_end}
            return {"instrumentType": "EQUITY", "currentTradingPeriod": {"regular": session}}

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


@pytest.mark.parametrize(
    ("session_day", "report", "marked"),
    [
        pytest.param("2027-01-15", "2027-01-19 07:00", 1, id="before the reopening"),
        pytest.param("2027-01-18", "2027-01-19 07:00", 1, id="Yahoo lists the holiday as a session"),
        pytest.param("2027-01-15", "2027-01-19 16:05", 0, id="after the reopening"),
    ],
)
def test_earnings_after_a_market_holiday(monkeypatch, session_day, report, marked):
    friday = pd.Timestamp("2027-01-15", tz=NEW_YORK)  # Monday the 18th is Martin Luther King Jr. Day
    friday_evening = friday + timedelta(hours=17.5)
    monkeypatch.setattr(pd.Timestamp, "now", lambda tz=None: friday_evening.tz_convert(tz), raising=False)
    prices = fake_prices(100, last_day=friday)
    session_end = pd.Timestamp(session_day, tz=NEW_YORK) + timedelta(hours=16)
    earnings = pd.DataFrame(index=pd.DatetimeIndex([pd.Timestamp(report, tz=NEW_YORK)]))
    days = build_days(prices, {"currentTradingPeriod": {"regular": {"end": session_end}}}, earnings, prices["Close"])

    assert (days.index[-1], days["Earnings_Next"].iloc[-1]) == (friday.tz_localize(None), marked)


def test_nyse_holidays():
    """The weekday closures in 2027 and 2028. New Year's Day 2028 is a Saturday and isn't moved."""
    holidays = NyseHolidays().holidays("2027-01-01", "2028-12-31")

    assert [str(day.date()) for day in holidays if day.weekday() < 5] == [
        "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
        "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
        "2028-01-17", "2028-02-21", "2028-04-14", "2028-05-29", "2028-06-19",
        "2028-07-04", "2028-09-04", "2028-11-23", "2028-12-25",
    ]  # fmt: skip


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


@pytest.fixture
def track_record(yahoo, tmp_path):
    """An empty track record, and earnings dates so that forecasts get saved."""
    yahoo.earnings["AAPL"] = [LAST_DAY - timedelta(days=60)]
    path = tmp_path / "forecasts.csv"
    path.write_text(",".join(daily.COLUMNS) + "\n")
    return path


def read_rows(path) -> list[dict]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def close_next_day(yahoo, days: int = 1):
    """Move Yahoo on by this many trading days. The earlier days stay the same."""
    last_day = LAST_DAY + pd.offsets.BDay(days)
    yahoo.prices["AAPL"] = fake_prices(1000 + days, last_day=last_day)
    yahoo.prices["^VIX"] = fake_prices(1000 + days, last_day=last_day)
    yahoo.session_end = last_day + timedelta(hours=16)


def test_daily_job_saves_the_range_the_api_gives(track_record):
    failures = daily.update(track_record, ["AAPL"])
    (row,) = read_rows(track_record)
    result = predict("AAPL").json()

    assert failures == []
    assert (row["date"], row["ticker"], row["held"], row["score"]) == ("2026-12-22", "AAPL", "", "")
    assert float(row["width"]) == pytest.approx(np.log(result["high"] / result["last_close"]), abs=1e-5)


def test_daily_job_changes_nothing_when_run_again(track_record):
    daily.update(track_record, ["AAPL"])
    before = track_record.read_bytes()

    assert daily.update(track_record, ["AAPL"]) == []
    assert track_record.read_bytes() == before


@pytest.mark.parametrize("days_later", [pytest.param(1, id="next day"), pytest.param(3, id="after missed runs")])
def test_daily_job_scores_the_day_after_the_forecast(yahoo, track_record, monkeypatch, days_later):
    daily.update(track_record, ["AAPL"])
    (saved,) = read_rows(track_record)
    close_next_day(yahoo, days_later)
    now = yahoo.session_end + timedelta(hours=1)
    monkeypatch.setattr(pd.Timestamp, "now", lambda tz=None: now.tz_convert(tz), raising=False)
    daily.update(track_record, ["AAPL"])
    scored, newest = read_rows(track_record)

    closes = yahoo.prices["AAPL"]["Close"]
    move, width = abs(np.log(closes.iloc[1000] / closes.iloc[999])), float(saved["width"])
    assert {column: scored[column] for column in daily.FORECAST_COLUMNS} == {
        column: saved[column] for column in daily.FORECAST_COLUMNS
    }
    assert scored["held"] == str(int(move <= width))
    assert float(scored["score"]) == pytest.approx(100 * (2 * width + 20 * max(move - width, 0)), abs=1e-3)
    assert newest["held"] == ""


def test_a_split_does_not_change_the_score(yahoo, track_record, monkeypatch):
    daily.update(track_record, ["AAPL"])
    before_split = track_record.read_bytes()
    close_next_day(yahoo)
    now = yahoo.session_end + timedelta(hours=1)
    monkeypatch.setattr(pd.Timestamp, "now", lambda tz=None: now.tz_convert(tz), raising=False)
    daily.update(track_record, ["AAPL"])
    without_split = read_rows(track_record)[0]

    track_record.write_bytes(before_split)
    yahoo.prices["AAPL"] /= 10  # Yahoo restates every earlier price
    daily.update(track_record, ["AAPL"])

    assert read_rows(track_record)[0] == without_split


@pytest.mark.parametrize(
    ("hours_after_close", "saves"),
    [
        pytest.param(-7, True, id="before the open"),
        pytest.param(-1, False, id="while trading"),
        pytest.param(1, False, id="closed but Yahoo is late"),
    ],
)
def test_daily_job_never_forecasts_a_day_that_has_started(yahoo, track_record, monkeypatch, hours_after_close, saves):
    yahoo.session_end = LAST_DAY + timedelta(days=1, hours=16)
    now = yahoo.session_end + timedelta(hours=hours_after_close)
    monkeypatch.setattr(pd.Timestamp, "now", lambda tz=None: now.tz_convert(tz), raising=False)
    failures = daily.update(track_record, ["AAPL"])

    assert (len(read_rows(track_record)), len(failures)) == ((1, 0) if saves else (0, 1))


def test_daily_job_waits_for_a_late_vix(yahoo, track_record):
    yahoo.prices["^VIX"] = yahoo.prices["^VIX"].iloc[:-1]

    assert len(daily.update(track_record, ["AAPL"])) == 1
    assert read_rows(track_record) == []


def test_one_failing_stock_does_not_stop_the_others(yahoo, track_record):
    yahoo.prices["NO_DATES"] = fake_prices(1000)
    yahoo.prices["SURPRISE"] = RuntimeError("something new")
    failures = daily.update(track_record, ["UNKNOWN", "NO_DATES", "SURPRISE", "AAPL"])

    assert [failure.split(":")[0] for failure in failures] == ["UNKNOWN", "NO_DATES", "SURPRISE"]
    assert [row["ticker"] for row in read_rows(track_record)] == ["AAPL"]


@pytest.mark.parametrize(("failed", "exit_code"), [(daily.MAX_FAILURES, 0), (daily.MAX_FAILURES + 1, 1)])
def test_daily_job_fails_when_many_stocks_do(track_record, monkeypatch, failed, exit_code):
    monkeypatch.setattr(daily, "read_tickers", lambda: ["AAPL", *["UNKNOWN"] * failed])
    monkeypatch.setattr("sys.argv", ["daily.py", str(track_record)])

    assert daily.main() == exit_code
    assert len(read_rows(track_record)) == 1


def test_daily_job_covers_the_us_stocks():
    tickers = daily.read_tickers()

    assert len(tickers) == len(set(tickers)) == 104
    assert {"AAPL", "BRK-B"} < set(tickers)
