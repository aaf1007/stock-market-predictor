# Stock Market Predictor

Forecasts the range a stock should close in next, using `yfinance` + `scikit-learn`, with a CLI and an API.

An earlier version predicted the price itself, but it did worse than guessing "no change" on all 104 stocks tested. How *much* a stock will move is easier to forecast than where it will go.

Both the CLI and the API call `forecast()` in `backend/forecast.py`, which downloads a ticker's prices, trains **one linear-regression model for that ticker** and forecasts a 90% range. Training is fast enough to run every time, so no models are saved.

## Current Model Design

- Model type: `LinearRegression` inside a `Pipeline(StandardScaler -> LinearRegression)`
- Data source: `yfinance`, last 10 years (at least 250 usable days, about a year)
- Forecast target: how much the next day will move (the log of its variance)
- Features:
  - `Variance_1`, `Variance_5`, `Variance_22`: how much the price moved over the last 1, 5 and 22 days
  - `Vix`: how much movement the market expects
  - `Earnings_Next`: whether the next day is the first to react to an earnings report
- Range: wide enough to have covered 90% of past moves, given their predicted size
- Validation: `TimeSeriesSplit`, compared with a simple range based on the last 20 days

A day that's still trading is left out, so during trading hours the range is for that day's close.

## Project Structure

```text
backend/
  main.py                               # CLI app
  app.py                                # API app
  routes.py                             # API endpoints
  schemas.py                            # API request and response fields
  forecast.py                           # Download, train, validate, forecast
  daily.py                              # Daily job that keeps the track record
  test_app.py                           # Tests with fake prices, no network needed
  requirements.txt
  requirements-dev.txt                  # Adds the test tools
  model/train/ticker_universe.tsv       # Ticker list, the daily job uses its US stocks
frontend/                               # Next.js starter page, not connected to the API yet
.github/workflows/daily.yml             # Runs the daily job on GitHub
```

## Live Track Record

After each US close, a GitHub Action runs `daily.py` on 104 US stocks. It scores the earlier forecasts whose next close is now known, then saves a new one for the next close. The results are in `forecasts.csv` on the [`track-record`](https://github.com/aaf1007/stock-market-predictor/blob/track-record/forecasts.csv) branch:

| Column | Meaning |
|---|---|
| `date`, `ticker` | The last close the forecast is based on |
| `width`, `simple_width` | How far the model's range and the simple 20-day range reach from that close, as a log move (0.02 is about 2%) |
| `earnings_next` | `1` if the next day is the first to react to an earnings report |
| `held` | `1` if the next close landed inside the model's range |
| `score`, `simple_score` | Interval scores in percent, lower is better |

Forecasts are never changed after they're saved, and the job won't save one once the next trading day has started. The commit times show when each one was made. A stock is skipped that day if its earnings dates or the day's VIX are missing.

To run it on your own file, from `backend/`:

```bash
echo date,ticker,width,simple_width,earnings_next,held,score,simple_score > forecasts.csv
python daily.py forecasts.csv
```

## Setup

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

From `backend/`:

```bash
python main.py    # CLI
python app.py     # API, with docs at http://localhost:8000/docs
```

CLI menu:

1. Predict price range
2. Get popular stocks
3. Exit

API endpoints:

- `POST /predict` with `{"ticker": "AAPL"}`: the range, how past ranges did and the last 90 closes
- `GET /popular`: names and prices of ten popular stocks

A `400` means the ticker can't be forecast. A `503` means Yahoo isn't responding.

## Test

From `backend/`:

```bash
pip install -r requirements-dev.txt
pytest
```

## Performance Snapshot

Measured on days the model hadn't seen, with prices up to 2026-12-24. The score is the interval score in percent: the range's width plus a penalty when the close lands outside it. **Lower is better.**

| Ticker | Range held (target 90%) | Score | Simple 20-day range |
|---|---:|---:|---:|
| `AAPL` | 90% | 7.82 | 8.64 |
| `T.TO` | 85% | 5.49 | 5.57 |
| **Average (104 US stocks)** | **89.5%** | **8.72** | **9.58** |

The model scored better than the simple range on 103 of the 104 stocks in `ticker_universe.tsv`.

Known weak spots:

- **Earnings days:** the range held on 85% of them. The simple range held on 46%.
- **Some tickers:** the range held as little as 84% of the time on a single stock. The CLI and the API show the figure for each ticker.
- **Missing earnings dates:** if Yahoo returns none for a stock, the range can be too narrow around reports, so the CLI and the API show a warning. A running API keeps the first dates it saw until it restarts.
- **Earnings dates that move:** the tests use Yahoo's final dates, so live results will be a bit worse when a company changes its date late.
