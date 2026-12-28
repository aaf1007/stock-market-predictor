"""Daily job: score the saved forecasts whose next close is known, then save one for the next close."""
import csv
import sys
from pathlib import Path

import pandas as pd

from forecast import MIN_DAYS, TickerError, build_days, download, predict_simple_width, predict_width, range_scores

UNIVERSE = Path(__file__).parent / "model/train/ticker_universe.tsv"
US_STOCKS = {"additional_large_caps", "major_us_stocks_mega_liquid"}
MAX_FAILURES = 10

# Widths are log moves, so the file holds none of Yahoo's prices and a later split changes nothing
FORECAST_COLUMNS = ["date", "ticker", "width", "simple_width", "earnings_next"]
COLUMNS = [*FORECAST_COLUMNS, "held", "score", "simple_score"]


class ForecastNotSavedError(Exception):
    """Saving this forecast would make the track record misleading."""


def read_tickers() -> list[str]:
    with UNIVERSE.open(newline="") as file:
        return [row["ticker"] for row in csv.DictReader(file, delimiter="\t") if row["category"] in US_STOCKS]


def score(row: dict, days: pd.DataFrame) -> None:
    """Fill in how a saved forecast did, if the close after it is known."""
    move = days.loc[days.index == row["date"], "Next_Move"].dropna()
    if move.empty:
        return
    width, simple_width = float(row["width"]), float(row["simple_width"])
    row["held"] = int(abs(move.iloc[0]) <= width)
    row["score"] = round(range_scores(move, width).iloc[0], 4)
    row["simple_score"] = round(range_scores(move, simple_width).iloc[0], 4)


def update_ticker(ticker: str, saved: list[dict]) -> list[dict]:
    """Score this ticker's saved forecasts, and return the new one if there's a new close."""
    prices, details, earnings, vix = download(ticker)
    days = build_days(prices, details, earnings, vix)
    if len(days) < MIN_DAYS:
        raise TickerError(f"only {len(days)} usable days, need {MIN_DAYS}")

    for row in saved:
        if row["held"] == "":
            score(row, days)

    past, newest = days.iloc[:-1], days.iloc[[-1]]
    newest_day = newest.index[0]
    if any(row["date"] == str(newest_day.date()) for row in saved):
        return []

    # Also true after the close when Yahoo is late with that day's prices
    session_start = pd.Timestamp(details["currentTradingPeriod"]["regular"]["start"])
    session_day = session_start.tz_localize(None).normalize()
    if session_day > newest_day and pd.Timestamp.now(tz="UTC") >= session_start:
        raise ForecastNotSavedError(f"the day after {newest_day.date()} has already started")
    if earnings is None:
        raise ForecastNotSavedError("no earnings dates, so the range could be too narrow")
    if vix.index[-1].tz_localize(None).normalize() < newest_day:
        raise ForecastNotSavedError(f"the VIX for {newest_day.date()} isn't out yet")

    forecast = {
        "date": str(newest_day.date()),
        "ticker": ticker,
        "width": round(float(predict_width(past, newest)[0]), 6),
        "simple_width": round(float(predict_simple_width(past, newest).iloc[0]), 6),
        "earnings_next": int(newest["Earnings_Next"].iloc[0]),
    }
    return [forecast | {"held": "", "score": "", "simple_score": ""}]


def update(path: Path, tickers: list[str]) -> list[str]:
    """Bring the track record up to date and return what failed."""
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    already_saved = len(rows)

    failures = []
    # One at a time, because yfinance's cache can lock when threads create it together
    for ticker in tickers:
        try:
            rows += update_ticker(ticker, [row for row in rows if row["ticker"] == ticker])
        except Exception as err:  # a missed day can't be added later, so no error may cost the other stocks theirs
            failures.append(f"{ticker}: {type(err).__name__}: {err}")

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows) - already_saved} new forecasts, {len(failures)} of {len(tickers)} stocks failed")
    return failures


def main() -> int:
    failures = update(Path(sys.argv[1]), read_tickers())
    print("\n".join(failures))
    return int(len(failures) > MAX_FAILURES)


if __name__ == "__main__":
    sys.exit(main())
