import sqlite3
from pathlib import Path
import pandas as pd

DB = Path(__file__).resolve().parents[1] / "data" / "air.db"

with sqlite3.connect(DB) as con:
    df = pd.read_sql("SELECT * FROM hourly", con, parse_dates=["time"])

    # 1. Quality checks
    print("Missing values:\n", df.isna().sum())
    print("Duplicates:", df.duplicated(["city", "time"]).sum())
    print(df.describe().round(1))

    # 2. Remove duplicates and impossible values
    df = df.drop_duplicates(["city", "time"])
    for col in ["pm2_5", "pm10", "wind_speed_10m", "precipitation"]:
        df[col] = df[col].mask(df[col] < 0)

    # 3. One row per city per day
    df["date"] = df["time"].dt.normalize()
    daily = df.groupby(["city", "date"], as_index=False).agg(
        pm25=("pm2_5", "mean"),
        pm10=("pm10", "mean"),
        temp=("temperature_2m", "mean"),
        humidity=("relative_humidity_2m", "mean"),
        wind=("wind_speed_10m", "mean"),
        rain=("precipitation", lambda s: s.sum(min_count=1)),
    )

    # 4. Target: is tomorrow's PM2.5 above 60?
    tomorrow = daily.groupby("city")["pm25"].shift(-1)
    daily["bad_tomorrow"] = (tomorrow > 60).astype(int)
    daily = daily[tomorrow.notna()].dropna()

    daily.to_sql("daily", con, if_exists="replace", index=False)

print("\nDaily rows:", len(daily))
print("\nShare of bad days by city:")
print(daily.groupby("city")["bad_tomorrow"].mean().sort_values(ascending=False).round(2))