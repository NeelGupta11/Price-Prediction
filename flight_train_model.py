"""
Flight Price Prediction - Training Script
Run locally: python train_flight_price_model.py
"""

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import xgboost as xgb

# =====================================
# 1. Load data (point this at your local CSV)
# =====================================

DATA_PATH = "flights.csv"  # change to your local path

df = pd.read_csv(DATA_PATH)

df = df.drop(columns=[c for c in ["index"] if c in df.columns])

# =====================================
# 2. Feature engineering
#    (same logic as the notebook, just as a function so the
#     API can reuse it later without copy-pasting)
# =====================================

def duration_to_minutes(d):
    d = str(d).strip()
    hours = 0
    minutes = 0
    if "h" in d:
        hours = int(d.split("h")[0].strip())
        d = d.split("h")[1]
    if "min" in d:
        minutes = int(d.replace("min", "").strip())
    return hours * 60 + minutes


STOP_MAP = {"non-stop": 0, "1 stop": 1, "2 stops": 2, "3 stops": 3}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["date_of_journey"] = pd.to_datetime(df["date_of_journey"], format="%Y-%m-%d")
    df["journey_day"] = df["date_of_journey"].dt.day
    df["journey_month"] = df["date_of_journey"].dt.month
    df["journey_weekday"] = df["date_of_journey"].dt.weekday

    df["dep_hour"] = pd.to_datetime(df["dep_time"], format="%H:%M").dt.hour
    df["dep_minute"] = pd.to_datetime(df["dep_time"], format="%H:%M").dt.minute

    df["arrival_hour"] = pd.to_datetime(df["Arrival_time"], format="%H:%M").dt.hour
    df["arrival_minute"] = pd.to_datetime(df["Arrival_time"], format="%H:%M").dt.minute

    df["duration_mins"] = df["Duration"].apply(duration_to_minutes)
    df["stops_count"] = df["Total_stops"].map(STOP_MAP)

    df = df.drop(columns=[
        "date_of_journey", "dep_time", "Arrival_time", "Duration",
        "Total_stops", "route", "Additional_info"
    ], errors="ignore")

    return df


df = engineer_features(df)

# =====================================
# 3. Define feature groups
# =====================================

CATEGORICAL_FEATURES = ["airline", "Source", "destination"]
NUMERIC_FEATURES = [
    "journey_day", "journey_month", "journey_weekday",
    "dep_hour", "dep_minute", "arrival_hour", "arrival_minute",
    "duration_mins", "stops_count"
]

X = df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
y = df["Price"]

# =====================================
# 4. Build the pipeline
#    ColumnTransformer handles one-hot encoding of categoricals
#    and passes numeric columns through untouched.
# =====================================

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ],
    remainder="passthrough"  # numeric features pass through as-is
)

pipeline = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    ))
])

# =====================================
# 5. Train / test split + fit
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

pipeline.fit(X_train, y_train)

# =====================================
# 6. Evaluate
# =====================================

preds = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)

print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R²:   {r2:.4f}")

# =====================================
# 7. Save the full pipeline (preprocessing + model together)
# =====================================

joblib.dump(pipeline, "flight_price_model.pkl")
print("Saved pipeline to flight_price_model.pkl")