import sqlite3
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from features import DB, FEATURES

UNSEEN = ["Lucknow", "Visakhapatnam", "Pune"]

with sqlite3.connect(DB) as con:
    df = pd.read_sql("SELECT * FROM features", con, parse_dates=["date"])

seen = df[~df["city"].isin(UNSEEN)]
train = seen[seen["date"] < "2024-12-01"]
valid = seen[(seen["date"] >= "2024-12-01") & (seen["date"] < "2025-12-01")]
test = seen[seen["date"] >= "2025-12-01"]
new_cities = df[df["city"].isin(UNSEEN) & (df["date"] >= "2025-12-01")]

def report(name, y, pred):
    print(f"{name:22} recall={recall_score(y, pred):.2f} "
          f"precision={precision_score(y, pred, zero_division=0):.2f} "
          f"f1={f1_score(y, pred):.2f}")

print("VALIDATION")
report("Baseline", valid["bad_tomorrow"], valid["pm25"] > 60)

models = {
    "Logistic regression": make_pipeline(StandardScaler(),
                                         LogisticRegression(max_iter=1000)),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=3,
                             learning_rate=0.03, subsample=0.8,
                             random_state=42),
}

best = None
for name, model in models.items():
    model.fit(train[FEATURES], train["bad_tomorrow"])
    prob = model.predict_proba(valid[FEATURES])[:, 1]
    score, cut = max((f1_score(valid["bad_tomorrow"], prob >= t), t)
                     for t in np.arange(0.2, 0.71, 0.05))
    report(name, valid["bad_tomorrow"], prob >= cut)
    if best is None or score > best[0]:
        best = (score, cut, name, model)

_, cut, name, model = best
print("\nChosen:", name, "threshold:", round(cut, 2))

for label, part in [("TEST: known cities", test), ("TEST: unseen cities", new_cities)]:
    print("\n" + label)
    report("Baseline", part["bad_tomorrow"], part["pm25"] > 60)
    report(name, part["bad_tomorrow"], model.predict_proba(part[FEATURES])[:, 1] >= cut)

joblib.dump({"model": model, "threshold": float(cut)}, DB.parent / "model.joblib")