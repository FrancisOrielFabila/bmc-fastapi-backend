# import joblib
# import pandas as pd
# import numpy as np

# # ================================
# # LOAD ALL MODELS AT STARTUP
# # ================================

# MODEL_PATHS = {
#     "1d": "models/random_forest_1d.joblib",
#     "7d": "models/random_forest_7d.joblib",
#     "14d": "models/random_forest_14d.joblib",
#     "30d": "models/random_forest_30d.joblib",
# }

# models = {}

# for key, path in MODEL_PATHS.items():
#     model_package = joblib.load(path)
#     models[key] = model_package

# print("All models loaded successfully.")


# # ================================
# # GENERIC PREDICTION FUNCTION
# # ================================

# def predict_price(model_package, features_dict):
#     model = model_package["model"]
#     feature_columns = model_package["feature_columns"]

#     # Convert to DataFrame with correct column order
#     X_input = pd.DataFrame([features_dict])[feature_columns]

#     # Predict in log space
#     pred_log = model.predict(X_input)[0]

#     # Convert back to original scale
#     pred = np.exp(pred_log)

#     return round(pred, 2)


# # ================================
# # MAIN FORECAST FUNCTION
# # ================================

# def generate_forecast(features_dict):
#     results = {}

#     results["pred_1d"] = predict_price(models["1d"], features_dict)
#     results["pred_7d"] = predict_price(models["7d"], features_dict)
#     results["pred_14d"] = predict_price(models["14d"], features_dict)
#     results["pred_30d"] = predict_price(models["30d"], features_dict)

#     return results