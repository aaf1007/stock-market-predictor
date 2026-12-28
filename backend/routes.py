import yfinance as yf
from fastapi import APIRouter, HTTPException

from forecast import YAHOO_ERRORS, TickerError, YahooUnavailableError, forecast
from schemas import PopularResponse, PopularStock, PredictRequest, PredictResponse

router = APIRouter()

POPULAR_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "BRK-B", "JPM", "V"]


# Plain "def" on purpose: FastAPI runs these in threads, so a slow Yahoo call doesn't block other requests
@router.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest):
    try:
        return forecast(body.ticker)
    except TickerError as err:
        raise HTTPException(status_code=400, detail=str(err))
    except YahooUnavailableError as err:
        raise HTTPException(status_code=503, detail=str(err))


@router.get("/popular", response_model=PopularResponse)
def popular():
    stocks = []
    for ticker_sym in POPULAR_TICKERS:
        try:
            info = yf.Ticker(ticker_sym).info
        except YAHOO_ERRORS:
            continue
        price = info.get("regularMarketPrice") or info.get("previousClose") or 0.0
        name = info.get("longName") or ticker_sym
        stocks.append(PopularStock(ticker=ticker_sym, name=name, price=round(float(price), 2)))
    if not stocks:
        raise HTTPException(status_code=503, detail=str(YahooUnavailableError()))
    return PopularResponse(stocks=stocks)
