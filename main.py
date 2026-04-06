from fastapi import FastAPI, HTTPException
from schemas import (
    PricePredictionRequest,
    PricePredictionResponse,
    MarketMovementResponse
)
from predictor import predict_wholesale_price
from movement import get_market_movement

app = FastAPI(title="BMC Wholesale Price API")


@app.get("/")
def root():
    return {"message": "BMC Wholesale Price API is running."}


@app.post("/predict-price", response_model=PricePredictionResponse)
def predict_price(request: PricePredictionRequest):
    try:
        raw_predicted_price = predict_wholesale_price(
            market=request.market,
            month_num=request.month_num,
            day_of_week=request.day_of_week,
            lag_1_price=request.lag_1_price,
            rolling_mean_3=request.rolling_mean_3
        )

        suggested_price_2dp = round(raw_predicted_price, 2)
        suggested_price_whole = round(raw_predicted_price)

        return {
            "raw_predicted_price": raw_predicted_price,
            "suggested_price_2dp": suggested_price_2dp,
            "suggested_price_whole": suggested_price_whole,
            "message": "Prediction successful."
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/market-movement/{market}", response_model=MarketMovementResponse)
def market_movement(market: str):
    try:
        return get_market_movement(market)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))