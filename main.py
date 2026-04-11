from datetime import datetime, timedelta
from google.cloud.firestore_v1.base_query import FieldFilter
from fastapi import FastAPI, HTTPException
import numpy as np
import pandas as pd
import firebase_admin
from firebase_admin import credentials, firestore
import joblib
import json
import os

# ================================
# APP INIT
# ================================

app = FastAPI(title="BMC Pricing & Prediction Service")

# ================================
# FIRESTORE INIT
# ================================

db = None

def init_firestore():
    global db

    if db is not None:
        return db

    try:
        if not firebase_admin._apps:
            firebase_key_json = os.getenv("FIREBASE_KEY_JSON")

            if firebase_key_json:
                cred = credentials.Certificate(json.loads(firebase_key_json))
            else:
                cred = credentials.Certificate("firebase_key.json")

            firebase_admin.initialize_app(cred)

        db = firestore.client()
        return db

    except Exception as e:
        raise RuntimeError(f"Firestore initialization failed: {str(e)}")

# ================================
# MODEL LOADING
# ================================

MODEL_PATHS = {
    "1d": "models/random_forest_1d.joblib",
    "7d": "models/random_forest_7d.joblib",
    "14d": "models/random_forest_14d.joblib",
    "30d": "models/random_forest_30d.joblib"
}

models = {}

def load_models():
    for key, path in MODEL_PATHS.items():
        print(f"Loading model [{key}] from: {path}")

        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing model file: {path}")

        model_package = joblib.load(path)

        if "model" not in model_package or "feature_columns" not in model_package:
            raise ValueError(f"{path} missing required keys")

        models[key] = model_package

    print("All models loaded successfully.")

load_models()

# ================================
# HEALTH CHECK
# ================================

@app.get("/")
def root():
    return {"message": "BMC Backend Running"}

@app.get("/health")
def health():
    return {"status": "ok"}

# ================================
# RAW -> BASELINE RECOMPUTE
# ================================

def get_recent_raw_market_prices(days: int = 7):
    firestore_db = init_firestore()

    cutoff_date = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d")

    docs = firestore_db.collection("raw_market_prices") \
        .where(filter=FieldFilter("date", ">=", cutoff_date)) \
        .get()

    rows = []

    for doc in docs:
        data = doc.to_dict()

        if "date" not in data:
            continue
        if "market" not in data:
            continue
        if "pricePerKg" not in data:
            continue

        try:
            price = float(data["pricePerKg"])
        except (TypeError, ValueError):
            continue

        rows.append({
            "date": data["date"],
            "market": str(data["market"]).strip(),
            "pricePerKg": price
        })

    return rows


def recompute_baseline_daily_prices(days: int = 7):
    firestore_db = init_firestore()

    raw_rows = get_recent_raw_market_prices(days=days)

    if not raw_rows:
        raise ValueError(f"No raw_market_prices records found in the last {days} days.")

    grouped = {}

    for row in raw_rows:
        date_str = row["date"]

        if date_str not in grouped:
            grouped[date_str] = {
                "prices": [],
                "markets": set()
            }

        grouped[date_str]["prices"].append(float(row["pricePerKg"]))
        grouped[date_str]["markets"].add(row["market"])

    updated_dates = []

    for date_str in sorted(grouped.keys()):
        prices = grouped[date_str]["prices"]
        markets = sorted(list(grouped[date_str]["markets"]))

        if not prices:
            continue

        baseline_price = round(float(sum(prices) / len(prices)), 2)

        payload = {
            "date": date_str,
            "baseline_price": baseline_price,
            "source_count": len(markets),
            "sources_used": markets,
            "created_at": firestore.SERVER_TIMESTAMP
        }

        firestore_db.collection("baseline_daily_prices").document(date_str).set(payload)
        updated_dates.append({
            "date": date_str,
            "baseline_price": baseline_price,
            "source_count": len(markets),
            "sources_used": markets
        })

    return {
        "days_window": days,
        "updated_count": len(updated_dates),
        "updated_dates": updated_dates
    }

# ================================
# BASELINE DATA
# ================================

def get_baseline_daily_series():
    firestore_db = init_firestore()

    docs = firestore_db.collection("baseline_daily_prices") \
        .order_by("date") \
        .get()

    series = []

    for doc in docs:
        data = doc.to_dict()

        if "date" not in data or "baseline_price" not in data:
            raise ValueError(f"Invalid document: {doc.id}")

        series.append({
            "date": data["date"],
            "baseline_price": float(data["baseline_price"])
        })

    if len(series) < 7:
        raise ValueError(f"Not enough data. Found {len(series)}")

    return series


def get_forecast_target_date_from_latest_baseline(latest_baseline_date_str: str):
    latest_baseline_date = datetime.strptime(latest_baseline_date_str, "%Y-%m-%d")
    target_date = latest_baseline_date + timedelta(days=1)
    return target_date.strftime("%Y-%m-%d")

# ================================
# FEATURE ENGINEERING
# ================================

def build_latest_features_from_baseline_series():
    series = get_baseline_daily_series()

    prices = [row["baseline_price"] for row in series]
    latest_date_str = series[-1]["date"]

    latest_date = datetime.strptime(latest_date_str, "%Y-%m-%d")

    features_dict = {
        "lag_1_price": prices[-1],
        "lag_2_price": prices[-2],
        "lag_7_price": prices[-7],
        "rolling_mean_3": float(np.mean(prices[-3:])),
        "rolling_mean_7": float(np.mean(prices[-7:])),
        "price_momentum": prices[-1] - prices[-2],
        "month_sin": float(np.sin(2 * np.pi * latest_date.month / 12)),
        "month_cos": float(np.cos(2 * np.pi * latest_date.month / 12)),
        "day_sin": float(np.sin(2 * np.pi * latest_date.weekday() / 7)),
        "day_cos": float(np.cos(2 * np.pi * latest_date.weekday() / 7)),
    }

    return {
        "latest_date": latest_date_str,
        "features": features_dict
    }

# ================================
# PREDICTION
# ================================

def generate_forecasts(features_dict):
    results = {}

    for key, package in models.items():
        model = package["model"]
        feature_columns = package["feature_columns"]

        X_input = pd.DataFrame([features_dict])[feature_columns]

        pred_log = model.predict(X_input)[0]
        pred = float(np.exp(pred_log))

        results[f"pred_{key}"] = round(pred, 2)

    return results

# ================================
# PREVIOUS DAY MOVEMENT
# ================================

def get_previous_day_market_movement(forecast_date: str):
    firestore_db = init_firestore()

    yesterday = datetime.strptime(forecast_date, "%Y-%m-%d") - timedelta(days=1)
    yesterday_str = yesterday.strftime("%Y-%m-%d")

    doc = firestore_db.collection("daily_forecasts").document(yesterday_str).get()

    if not doc.exists:
        return 0.0

    data = doc.to_dict()
    pricing = data.get("pricing", {})

    if not pricing.get("threshold_reached", False):
        return 0.0

    return float(pricing.get("market_movement_value", 0.0))

# ================================
# SAVE FORECAST
# ================================

def save_daily_forecast_to_firestore(forecast_date, features_dict, forecasts, latest_baseline_date):
    firestore_db = init_firestore()

    predicted_price = float(forecasts["pred_1d"])
    previous_day_market_movement = get_previous_day_market_movement(forecast_date)
    current_market_price = predicted_price + previous_day_market_movement

    firestore_payload = {
        "date": forecast_date,
        "baseline_reference_date": latest_baseline_date,

        "forecast": {
            "pred_1d": forecasts["pred_1d"],
            "pred_7d": forecasts["pred_7d"],
            "pred_14d": forecasts["pred_14d"],
            "pred_30d": forecasts["pred_30d"],
        },

        "pricing": {
            "predicted_price": predicted_price,
            "previous_day_market_movement": previous_day_market_movement,
            "average_completed_transaction_price": None,
            "market_movement_value": 0.0,
            "current_market_price": current_market_price,
            "completed_transaction_count": 0,
            "threshold_reached": False,
        },

        "features_used": features_dict,
        "generated_at": firestore.SERVER_TIMESTAMP,
        "updated_at": firestore.SERVER_TIMESTAMP
    }

    firestore_db.collection("daily_forecasts").document(forecast_date).set(firestore_payload)

    return {
        "date": forecast_date,
        "baseline_reference_date": latest_baseline_date,
        "forecast": firestore_payload["forecast"],
        "pricing": firestore_payload["pricing"]
    }

# ================================
# MARKET MOVEMENT HELPERS
# ================================

def get_completed_transaction_prices_for_date(target_date_str: str):
    firestore_db = init_firestore()

    target_date = datetime.strptime(target_date_str, "%Y-%m-%d")
    start_of_day = target_date.replace(hour=0, minute=0, second=0, microsecond=0)
    end_of_day = start_of_day + timedelta(days=1)

    docs = firestore_db.collection("transactions") \
        .where(filter=FieldFilter("status", "==", "completed")) \
        .where(filter=FieldFilter("completedAt", ">=", start_of_day)) \
        .where(filter=FieldFilter("completedAt", "<", end_of_day)) \
        .get()

    prices = []

    for doc in docs:
        data = doc.to_dict()

        if "finalPricePerKg" not in data:
            continue

        price = data["finalPricePerKg"]

        if price is None:
            continue

        prices.append(float(price))

    return prices


def calculate_market_movement_state(
    predicted_price: float,
    previous_day_market_movement: float,
    completed_prices: list[float],
    threshold: int = 6
):
    completed_transaction_count = len(completed_prices)
    opening_market_price = float(predicted_price + previous_day_market_movement)

    if completed_transaction_count < threshold:
        return {
            "average_completed_transaction_price": None,
            "market_movement_value": 0.0,
            "current_market_price": round(opening_market_price, 2),
            "completed_transaction_count": completed_transaction_count,
            "threshold_reached": False
        }

    average_completed_transaction_price = float(sum(completed_prices) / completed_transaction_count)
    market_movement_value = float(average_completed_transaction_price - predicted_price)
    current_market_price = float(average_completed_transaction_price)

    return {
        "average_completed_transaction_price": round(average_completed_transaction_price, 2),
        "market_movement_value": round(market_movement_value, 2),
        "current_market_price": round(current_market_price, 2),
        "completed_transaction_count": completed_transaction_count,
        "threshold_reached": True
    }


def update_market_movement_in_firestore(forecast_date: str, threshold: int = 6):
    firestore_db = init_firestore()

    doc_ref = firestore_db.collection("daily_forecasts").document(forecast_date)
    doc = doc_ref.get()

    if not doc.exists:
        raise ValueError(f"No daily forecast document found for {forecast_date}")

    forecast_data = doc.to_dict()
    pricing = forecast_data.get("pricing", {})

    if "predicted_price" not in pricing:
        raise ValueError(f"'pricing.predicted_price' missing in daily forecast document for {forecast_date}")

    predicted_price = float(pricing["predicted_price"])
    previous_day_market_movement = float(pricing.get("previous_day_market_movement", 0.0))

    completed_prices = get_completed_transaction_prices_for_date(forecast_date)

    movement_state = calculate_market_movement_state(
        predicted_price=predicted_price,
        previous_day_market_movement=previous_day_market_movement,
        completed_prices=completed_prices,
        threshold=threshold
    )

    update_payload = {
        "pricing.average_completed_transaction_price": movement_state["average_completed_transaction_price"],
        "pricing.market_movement_value": movement_state["market_movement_value"],
        "pricing.current_market_price": movement_state["current_market_price"],
        "pricing.completed_transaction_count": movement_state["completed_transaction_count"],
        "pricing.threshold_reached": movement_state["threshold_reached"],
        "updated_at": firestore.SERVER_TIMESTAMP
    }

    doc_ref.update(update_payload)

    return {
        "date": forecast_date,
        "predicted_price": predicted_price,
        "previous_day_market_movement": previous_day_market_movement,
        "average_completed_transaction_price": movement_state["average_completed_transaction_price"],
        "market_movement_value": movement_state["market_movement_value"],
        "current_market_price": movement_state["current_market_price"],
        "completed_transaction_count": movement_state["completed_transaction_count"],
        "threshold_reached": movement_state["threshold_reached"],
        "threshold": threshold,
        "completed_prices_used": completed_prices
    }

# ================================
# ENDPOINTS
# ================================

@app.post("/recompute-baselines")
def recompute_baselines():
    try:
        result = recompute_baseline_daily_prices(days=7)

        return {
            "message": "Baseline daily prices recomputed successfully.",
            "data": result
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/baseline-daily-prices")
def get_baseline_daily_prices():
    try:
        firestore_db = init_firestore()

        docs = firestore_db.collection("baseline_daily_prices") \
            .order_by("date") \
            .get()

        results = []

        for doc in docs:
            data = doc.to_dict()
            results.append(data)

        return {
            "count": len(results),
            "data": results
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate-forecast")
def generate_forecast():
    try:
        feature_result = build_latest_features_from_baseline_series()
        forecasts = generate_forecasts(feature_result["features"])

        latest_baseline_date = feature_result["latest_date"]
        forecast_target_date = get_forecast_target_date_from_latest_baseline(latest_baseline_date)

        saved = save_daily_forecast_to_firestore(
            forecast_target_date,
            feature_result["features"],
            forecasts,
            latest_baseline_date
        )

        return {"message": "Forecast saved", "data": saved}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/forecast/today")
def get_forecast_today():
    try:
        latest_baseline_date = build_latest_features_from_baseline_series()["latest_date"]
        forecast_target_date = get_forecast_target_date_from_latest_baseline(latest_baseline_date)

        doc = init_firestore().collection("daily_forecasts").document(forecast_target_date).get()

        if not doc.exists:
            raise HTTPException(status_code=404, detail="No forecast found")

        data = doc.to_dict()
        forecast = data.get("forecast", {})

        return {
            "date": data["date"],
            "baseline_reference_date": data.get("baseline_reference_date"),
            "pred_1d": forecast.get("pred_1d"),
            "pred_7d": forecast.get("pred_7d"),
            "pred_14d": forecast.get("pred_14d"),
            "pred_30d": forecast.get("pred_30d")
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/pricing/today")
def get_pricing_today():
    try:
        latest_baseline_date = build_latest_features_from_baseline_series()["latest_date"]
        forecast_target_date = get_forecast_target_date_from_latest_baseline(latest_baseline_date)

        doc = init_firestore().collection("daily_forecasts").document(forecast_target_date).get()

        if not doc.exists:
            raise HTTPException(status_code=404, detail="No pricing data found")

        data = doc.to_dict()
        pricing = data.get("pricing", {})

        return {
            "date": data["date"],
            "baseline_reference_date": data.get("baseline_reference_date"),
            "predicted_price": pricing.get("predicted_price"),
            "previous_day_market_movement": pricing.get("previous_day_market_movement", 0),
            "average_completed_transaction_price": pricing.get("average_completed_transaction_price"),
            "market_movement_value": pricing.get("market_movement_value", 0),
            "current_market_price": pricing.get("current_market_price"),
            "completed_transaction_count": pricing.get("completed_transaction_count", 0),
            "threshold_reached": pricing.get("threshold_reached", False)
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/update-market-movement")
def update_market_movement():
    try:
        latest_baseline_date = build_latest_features_from_baseline_series()["latest_date"]
        forecast_date = get_forecast_target_date_from_latest_baseline(latest_baseline_date)

        updated_data = update_market_movement_in_firestore(
            forecast_date=forecast_date,
            threshold=6
        )

        return {
            "message": "Market movement updated successfully.",
            "date": forecast_date,
            "updated_data": updated_data
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))