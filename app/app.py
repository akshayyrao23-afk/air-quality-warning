import sys
from pathlib import Path
import joblib
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from features import FEATURES, make_features

TRAINED = ["Delhi", "Patna", "Jaipur", "Kolkata", "Mumbai", "Chennai", "Kochi",
           "Bengaluru", "Hyderabad", "Shimla", "Dehradun", "Guwahati"]

def get_json(url, params):
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()

@st.cache_data(ttl=3600)
def locate(city):
    data = get_json("https://geocoding-api.open-meteo.com/v1/search",
                    {"name": city, "count": 1, "countryCode": "IN"})
    return data.get("results", [None])[0]

@st.cache_data(ttl=3600)
def recent_days(lat, lon):
    base = {"latitude": lat, "longitude": lon, "timezone": "Asia/Kolkata",
            "past_days": 10, "forecast_days": 1}
    air = get_json("https://air-quality-api.open-meteo.com/v1/air-quality",
                   {**base, "hourly": "pm2_5,pm10"})
    weather = get_json("https://api.open-meteo.com/v1/forecast",
                       {**base, "hourly": "temperature_2m,relative_humidity_2m,"
                                          "wind_speed_10m,precipitation"})
    df = pd.DataFrame(air["hourly"]).merge(pd.DataFrame(weather["hourly"]), on="time")
    df["date"] = pd.to_datetime(df["time"]).dt.normalize()
    return df.groupby("date", as_index=False).agg(
        pm25=("pm2_5", "mean"), pm10=("pm10", "mean"),
        temp=("temperature_2m", "mean"), humidity=("relative_humidity_2m", "mean"),
        wind=("wind_speed_10m", "mean"), rain=("precipitation", "sum"))

st.title("Air Quality Early Warning")
city = st.text_input("Enter an Indian city", "Delhi")

if city:
    place = locate(city.strip())
    if place is None:
        st.error("City not found. Check the spelling.")
        st.stop()

    daily = recent_days(place["latitude"], place["longitude"])
    daily["city"] = place["name"]
    data = make_features(daily)
    if data.empty:
        st.error("Not enough recent data for this city.")
        st.stop()

    saved = joblib.load(ROOT / "data" / "model.joblib")
    latest = data.tail(1)
    prob = float(saved["model"].predict_proba(latest[FEATURES])[0, 1])

    st.subheader(f"{place['name']}, {place.get('admin1', '')}")
    st.metric("Today's estimated PM2.5 (µg/m³)", f"{latest['pm25'].iloc[0]:.0f}")
    st.metric("Model score for a bad day tomorrow", f"{prob:.0%}")

    if prob >= saved["threshold"]:
        st.error("Warning: tomorrow's air is likely to be unhealthy.")
    else:
        st.success("Tomorrow's air is likely to stay within the limit.")

    if place["name"] not in TRAINED:
        st.info("This city was not used in training, so treat the result with caution.")

    st.line_chart(daily.set_index("date")["pm25"])
    st.caption("Based on Open-Meteo model estimates, including forecast hours for today.")