import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

DB = Path(__file__).resolve().parents[1] / "data" / "air.db"

FEATURES = ["pm25", "pm10", "temp", "humidity", "wind", "rain",
            "pm25_lag1", "pm25_lag2", "pm25_week", "pm25_change",
            "month_sin", "month_cos"]

def make_features(daily):
    df = daily.sort_values(["city", "date"]).copy()
    pm = df.groupby("city")["pm25"]
    df["pm25_lag1"] = pm.shift(1)
    df["pm25_lag2"] = pm.shift(2)
    df["pm25_week"] = pm.transform(lambda s: s.rolling(7).mean())
    df["pm25_change"] = df["pm25"] - df["pm25_lag1"]
    angle = 2 * np.pi * df["date"].dt.month / 12
    df["month_sin"] = np.sin(angle)   # makes December and January neighbours
    df["month_cos"] = np.cos(angle)
    return df.dropna(subset=FEATURES)

if __name__ == "__main__":
    with sqlite3.connect(DB) as con:
        daily = pd.read_sql("SELECT * FROM daily", con, parse_dates=["date"])
        data = make_features(daily)
        data.to_sql("features", con, if_exists="replace", index=False)
    print(data.shape)
    print(data[FEATURES].head())