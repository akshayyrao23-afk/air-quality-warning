import sqlite3
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "images"
IMG.mkdir(exist_ok=True)

with sqlite3.connect(ROOT / "data" / "air.db") as con:
    df = pd.read_sql("SELECT * FROM daily", con, parse_dates=["date"])

df["month"] = df["date"].dt.month

def save(name, title):
    plt.title(title)
    plt.tight_layout()
    plt.savefig(IMG / name, dpi=150)
    plt.show()

# 1. Which months are worst?
table = df.pivot_table(index="city", columns="month", values="pm25")
plt.figure(figsize=(11, 6))
sns.heatmap(table, annot=True, fmt=".0f", cmap="YlOrRd")
save("month_heatmap.png", "Average PM2.5 by city and month")

# 2. What is related to pollution?
cols = ["pm25", "temp", "humidity", "wind", "rain"]
plt.figure(figsize=(7, 5))
sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
save("correlation.png", "Correlation with weather")

# 3. Year-on-year trend
df["year"] = df["date"].dt.year
trend = df[df["month"] <= 11].pivot_table(index="city", columns="year", values="pm25")
trend.plot.bar(figsize=(12, 5))
save("yearly_trend.png", "Average PM2.5, January to November")