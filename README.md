# Stock Market Predictor

Stock prediction project using `yfinance` + `scikit-learn`, with a CLI and an API.

Both call `forecast()` in `backend/forecast.py`, which downloads a ticker's prices, trains **one linear-regression model for that ticker** and forecasts the next close. Training is fast enough to run every time, so no models are saved.

## Current Model Design

- Model type: `LinearRegression` inside a `Pipeline(StandardScaler -> LinearRegression)`
- Data source: `yfinance`, last 365 trading days
- Forecast target: next-day close (`Close[t+1]`)
- Features:
  - `Close`
  - `Volume`
  - `Moving_Average` (20-day rolling mean)
  - `Volatility` (20-day rolling std)
- Validation: `TimeSeriesSplit`, compared with always guessing "no change"

Run it after the market closes. During trading hours the newest day isn't finished, so its price and volume aren't final.

## Project Structure

```text
backend/
  main.py                               # CLI app
  app.py                                # API app
  routes.py                             # API endpoints
  schemas.py                            # API request and response fields
  forecast.py                           # Download, train, validate, forecast
  test_app.py                           # Tests with fake prices, no network needed
  requirements.txt
  requirements-dev.txt                  # Adds the test tools
  model/train/ticker_universe.tsv       # Ticker list, not used yet
frontend/                               # Next.js starter page, not connected to the API yet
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

1. Predict stock price
2. Get popular stocks
3. Exit

API endpoints:

- `POST /predict` with `{"ticker": "AAPL"}`: the forecast, its error and the last 90 closes
- `GET /popular`: names and prices of ten popular stocks

A `400` means the ticker can't be forecast. A `503` means Yahoo isn't responding.

## Test

From `backend/`:

```bash
pip install -r requirements-dev.txt
pytest
```

## Performance Snapshot

The error is the RMSE of the **next-day return**, on days the model hadn't seen. Measured with prices up to 2026-12-24.

| Ticker | Model | Guessing "no change" |
|---|---:|---:|
| `AAPL` | 1.622% | 1.509% |
| `T.TO` | 2.061% | 1.790% |
| **Average (104 US stocks)** | **2.407%** | **2.116%** |

The model did worse than guessing that tomorrow's close equals today's on all 104 stocks in `ticker_universe.tsv`. Treat its forecast as a baseline to improve on, not as a reason to trade.
