# import json

# DATA_PATH = "current_market_prices.json"


# def get_market_movement(market: str):
#     with open(DATA_PATH, "r") as f:
#         data = json.load(f)

#     if market not in data:
#         raise ValueError("Market not found in current market data source.")

#     current_price = float(data[market]["current_price"])
#     previous_price = float(data[market]["previous_price"])

#     price_change = current_price - previous_price

#     if previous_price == 0:
#         percent_change = 0.0
#     else:
#         percent_change = (price_change / previous_price) * 100

#     if price_change > 0:
#         movement_label = "Upward"
#     elif price_change < 0:
#         movement_label = "Downward"
#     else:
#         movement_label = "Stable"

#     return {
#         "market": market,
#         "current_price": round(current_price, 2),
#         "previous_price": round(previous_price, 2),
#         "price_change": round(price_change, 2),
#         "percent_change": round(percent_change, 2),
#         "movement_label": movement_label
#     }
