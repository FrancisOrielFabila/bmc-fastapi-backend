# from pydantic import BaseModel, Field
# from typing import Optional


# class PricePredictionRequest(BaseModel):
#     market: str = Field(..., example="Taboan")
#     month_num: int = Field(..., ge=1, le=12, example=3)
#     day_of_week: str = Field(..., example="Monday")
#     lag_1_price: float = Field(..., ge=0, example=55.0)
#     rolling_mean_3: float = Field(..., ge=0, example=54.0)


# class PricePredictionResponse(BaseModel):
#     raw_predicted_price: float
#     suggested_price_2dp: float
#     suggested_price_whole: float
#     message: str


# class MarketMovementResponse(BaseModel):
#     market: str
#     current_price: float
#     previous_price: float
#     price_change: float
#     percent_change: float
#     movement_label: str
