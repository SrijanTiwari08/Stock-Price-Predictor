"""Predict the next trading day's close. Usage: python predict_stock.py"""
import joblib, pandas as pd
from train_stock import make_features

bundle = joblib.load("models/stock_model.pkl")  # only load PKL files you trust
df = pd.read_csv("data/all_stocks_5yr.csv", parse_dates=["date"])
d = make_features(df[df["Name"] == bundle["ticker"]])
last = d.iloc[[-1]]
ret = bundle["model"].predict(last[bundle["features"]])[0]
close = last["close"].iloc[0]
print(f"{bundle['ticker']} last close ({last['date'].iloc[0].date()}): {close:.2f}")
print(f"Predicted next close: {close * (1 + ret):.2f} ({ret:+.3%})")
