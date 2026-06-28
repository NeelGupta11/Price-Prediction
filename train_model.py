import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

# Load Dataset
df = pd.read_csv(
    "Hotel Dataset.csv",
    encoding="latin1"
)

# Clean Price
df["Total Price (USD)"] = (
    df["Total Price (USD)"]
    .replace(r'[\$,]', '', regex=True)
    .astype(float)
)

# Date Features
df["Check-in Date"] = pd.to_datetime(df["Check-in Date"])
df["Check-out Date"] = pd.to_datetime(df["Check-out Date"])

df["Stay_Duration"] = (
    df["Check-out Date"] -
    df["Check-in Date"]
).dt.days

df["Checkin_Month"] = (
    df["Check-in Date"].dt.month
)

df["Checkin_Year"] = (
    df["Check-in Date"].dt.year
)

df["Weekend_Checkin"] = (
    df["Check-in Date"].dt.dayofweek >= 5
).astype(int)

# Drop Columns
df = df.drop(
    columns=[
        "Booking ID",
        "Guest Name",
        "Check-in Date",
        "Check-out Date"
    ]
)

# Features & Target
X = df.drop(
    [
        "Total Price (USD)",
        "Payment Status"
    ],
    axis=1
)

y = df["Total Price (USD)"]

# Columns
cat_cols = X.select_dtypes(
    include="object"
).columns

num_cols = X.select_dtypes(
    exclude="object"
).columns

# Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            cat_cols
        ),
        (
            "num",
            "passthrough",
            num_cols
        )
    ]
)

# Model
model = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    random_state=42
)

# Pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train
pipeline.fit(
    X_train,
    y_train
)

# Save
joblib.dump(
    pipeline,
    "hotel_price_model.pkl"
)

print("Model Saved Successfully!")