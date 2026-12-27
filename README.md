# Air Quality Early Warning

Goal: predict whether tomorrow's average PM2.5 in a chosen city will exceed 60 µg/m³, so people can plan outdoor activity.

![App screenshot](images/app.png)

## App

Enter an Indian city to see today's estimated PM2.5, the model's score for a bad day tomorrow, the warning and a chart of recent PM2.5. The app flags cities that were not used in training.

## Data

Source: [Open-Meteo](https://open-meteo.com/) APIs (geocoding, air quality and weather).

- **Training period requested:** 1 January 2023 to 30 November 2026, hourly
- **Air quality:** PM2.5, PM10
- **Weather:** temperature, relative humidity, wind speed, precipitation
- **Cities (15):** Delhi, Lucknow, Patna, Jaipur, Kolkata, Mumbai, Chennai, Kochi, Visakhapatnam, Bengaluru, Hyderabad, Pune, Shimla, Dehradun, Guwahati

## Features

- Current day: PM2.5, PM10, temperature, humidity, wind, rain
- PM2.5 history: previous two days, 7-day average and daily change
- Season: month encoded with sine and cosine, so December and January are neighbours

## Modelling

- **Models compared:** logistic regression and XGBoost
- **Selection:** best F1 score on validation data, with a tuned decision threshold
- **Baseline:** if today's PM2.5 is above 60, predict that tomorrow's will be too

| Set | Cities | Dates |
|---|---|---|
| Train | 12 | Before 1 December 2024 |
| Validation | 12 | December 2024 to November 2025 |
| Test (known) | 12 | December 2025 onwards |
| Test (unseen) | Lucknow, Visakhapatnam, Pune | December 2025 onwards |

## Results (F1 score on test data)

| Test | XGBoost | Baseline |
|---|---|---|
| Known cities | 0.84 | 0.83 |
| Unseen cities | 0.80 | 0.81 |

XGBoost is slightly better than the baseline on known cities and slightly worse on unseen cities.

## Run locally

```
pip install -r requirements.txt
streamlit run app/app.py
```

To rebuild the data and model:

```
python src/collect_data.py
python src/clean_data.py
python src/features.py
python src/train.py
```

## Limitations

- Open-Meteo values are modelled estimates, not local station readings.
- Today's value includes forecast hours.
- The model adds little over the simple baseline.