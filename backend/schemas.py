from pydantic import BaseModel


class PredictRequest(BaseModel):
    ticker: str


class HistoryPoint(BaseModel):
    date: str
    close: float


class PredictResponse(BaseModel):
    ticker: str
    last_close: float
    predicted_price: float
    change: float
    return_pct: float
    mse: float
    rmse: float
    no_change_rmse: float
    history: list[HistoryPoint]


class PopularStock(BaseModel):
    ticker: str
    name: str
    price: float


class PopularResponse(BaseModel):
    stocks: list[PopularStock]
