import joblib
import pandas as pd

MODEL_PATH = "wholesale_rf_model_v1.joblib"
FEATURE_COLUMNS_PATH = "wholesale_feature_columns_v1.joblib"

model = joblib.load(MODEL_PATH)
feature_columns = joblib.load(FEATURE_COLUMNS_PATH)


def predict_wholesale_price(
    market: str,
    month_num: int,
    day_of_week: str,
    lag_1_price: float,
    rolling_mean_3: float,
):
    input_encoded = pd.DataFrame([[0] * len(feature_columns)], columns=feature_columns)

    input_encoded.at[0, "Month_num"] = month_num
    input_encoded.at[0, "lag_1_price"] = lag_1_price
    input_encoded.at[0, "rolling_mean_3"] = rolling_mean_3

    market_col = f"Market_{market}"
    day_col = f"Day_of_Week_{day_of_week}"

    if market_col in input_encoded.columns:
        input_encoded.at[0, market_col] = 1

    if day_col in input_encoded.columns:
        input_encoded.at[0, day_col] = 1

    predicted_price = float(model.predict(input_encoded)[0])
    return predicted_price
