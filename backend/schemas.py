from pydantic import BaseModel


class PredictRequest(BaseModel):
    ticker: str


class HistoryPoint(BaseModel):
    date: str
    close: float


class PredictResponse(BaseModel):
    ticker: str
    last_close: float
    last_close_date: str
    low: float
    high: float
    range_held: float
    range_score: float
    simple_range_score: float
    warning: str | None
    history: list[HistoryPoint]


class PopularStock(BaseModel):
    ticker: str
    name: str
    price: float


class PopularResponse(BaseModel):
    stocks: list[PopularStock]
