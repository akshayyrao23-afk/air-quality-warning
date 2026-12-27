import time, sqlite3
from pathlib import Path
import requests
import pandas as pd

CITIES = ["Delhi", "Lucknow", "Patna", "Jaipur", "Kolkata",
          "Mumbai", "Chennai", "Kochi", "Visakhapatnam", "Bengaluru",
          "Hyderabad", "Pune", "Shimla", "Dehradun", "Guwahati"]
START, END = "2023-01-01", "2026-11-30"
DB = Path(__file__).resolve().parents[1] / "data" / "air.db"
DB.parent.mkdir(exist_ok=True)

def get_json(url, params):
    for attempt in range(5):
        r = requests.get(url, params=params, timeout=120)
        if r.status_code != 429:          # 429 = too many requests
            r.raise_for_status()
            return r.json()
        print("Rate limit hit, waiting 60 seconds...")
        time.sleep(60)
    raise RuntimeError("Still rate limited. Run the script again later.")

def locate(city):
    data = get_json("https://geocoding-api.open-meteo.com/v1/search",
                    {"name": city, "count": 1, "countryCode": "IN"})
    return data["results"][0]

def fetch(url, place, cols):
    data = get_json(url, {"latitude": place["latitude"],
                          "longitude": place["longitude"],
                          "start_date": START, "end_date": END,
                          "hourly": cols, "timezone": "Asia/Kolkata"})
    return pd.DataFrame(data["hourly"])

with sqlite3.connect(DB) as con:
    con.execute("""CREATE TABLE IF NOT EXISTS hourly (
        city TEXT, time TEXT, pm2_5 REAL, pm10 REAL,
        temperature_2m REAL, relative_humidity_2m REAL,
        wind_speed_10m REAL, precipitation REAL)""")
    done = {row[0] for row in con.execute("SELECT DISTINCT city FROM hourly")}

    for city in CITIES:
        if city in done:
            continue
        place = locate(city)
        print(city, "->", place["name"], place.get("admin1"))
        air = fetch("https://air-quality-api.open-meteo.com/v1/air-quality",
                    place, "pm2_5,pm10")
        weather = fetch("https://archive-api.open-meteo.com/v1/archive", place,
                        "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation")
        df = air.merge(weather, on="time")
        df.insert(0, "city", city)
        df.to_sql("hourly", con, if_exists="append", index=False)
        con.commit()
        time.sleep(10)

    print(pd.read_sql("""SELECT city, COUNT(*) AS total_rows,
        SUM(pm2_5 IS NULL) AS missing_pm25 FROM hourly GROUP BY city""", con))