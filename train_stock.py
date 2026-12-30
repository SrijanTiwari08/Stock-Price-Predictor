"""Train a next-day stock return model.
Data: Kaggle 'camnugent/sandp500' (all_stocks_5yr.csv)
Usage: python train_stock.py --ticker AAPL
"""
import argparse, joblib
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["ret_1", "ret_5", "ma5_ratio", "ma20_ratio", "volatility", "vol_change", "range"]

def make_features(df):
    d = df.sort_values("date").copy()
    c = d["close"]
    d["ret_1"] = c.pct_change()
    d["ret_5"] = c.pct_change(5)
    d["ma5_ratio"] = c / c.rolling(5).mean() - 1
    d["ma20_ratio"] = c / c.rolling(20).mean() - 1
    d["volatility"] = d["ret_1"].rolling(20).std()
    d["vol_change"] = d["volume"] / d["volume"].rolling(20).mean() - 1
    d["range"] = (d["high"] - d["low"]) / c
    return d.replace([np.inf, -np.inf], np.nan)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/all_stocks_5yr.csv")
    p.add_argument("--ticker", default="AAPL")
    a = p.parse_args()

    raw = pd.read_csv(a.data, parse_dates=["date"])
    raw = raw[raw["Name"] == a.ticker]
    if raw.empty:
        raise SystemExit(f"Ticker {a.ticker} not found")
    d = make_features(raw)
    d["target"] = d["close"].shift(-1) / d["close"] - 1
    d = d.dropna(subset=FEATURES + ["target"])

    # Chronological splits: 70% train, 15% validation, 15% test (no shuffling)
    i, j = int(len(d) * .70), int(len(d) * .85)
    tr, va, te = d.iloc[:i], d.iloc[i:j], d.iloc[j:]
    models = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=200, max_depth=4, min_samples_leaf=20, random_state=42),
    }
    scores = {}
    for name, m in models.items():
        m.fit(tr[FEATURES], tr["target"])
        scores[name] = mean_absolute_error(va["target"], m.predict(va[FEATURES]))
    best = min(scores, key=scores.get)
    model = models[best]
    trval = d.iloc[:j]
    model.fit(trval[FEATURES], trval["target"])

    pred = model.predict(te[FEATURES])
    metrics = {
        "test_mae_return": float(mean_absolute_error(te["target"], pred)),
        "baseline_mae_return": float(mean_absolute_error(te["target"], np.zeros(len(te)))),
        "direction_accuracy": float(np.mean(np.sign(pred) == np.sign(te["target"]))),
        "always_up_accuracy": float(np.mean(te["target"] > 0)),
    }
    print("Chosen model:", best)
    for k, v in metrics.items():
        print(f"  {k}: {v:.5f}")
    joblib.dump({"model": model, "features": FEATURES, "ticker": a.ticker,
                 "metrics": metrics}, "models/stock_model.pkl", compress=3)
    print("Saved models/stock_model.pkl")

if __name__ == "__main__":
    main()
