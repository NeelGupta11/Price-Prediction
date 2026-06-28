from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib

# =====================================
# Load Trained Models
# =====================================

HOTEL_MODEL_PATH = "hotel_price_model.pkl"
FLIGHT_MODEL_PATH = "flight_price_model.pkl"

hotel_model = joblib.load(HOTEL_MODEL_PATH)
flight_pipeline = joblib.load(FLIGHT_MODEL_PATH)

# =====================================
# FastAPI App
# =====================================

app = FastAPI(
    title="Price Prediction API",
    description="Predict hotel booking prices and flight prices using XGBoost",
    version="1.0"
)

# =====================================
# CORS
# =====================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =====================================
# Home Route
# =====================================

@app.get("/")
def home():
    return {
        "message": "Price Prediction API Running",
        "routes": ["/predict (hotel)", "/flight_predict (flight)"]
    }


# =====================================================================
# HOTEL — untouched, same schema and route as before
# =====================================================================

class HotelInput(BaseModel):
    hotel_name: str
    room_type: str
    guests: int
    country: str
    booking_source: str
    stay_duration: int
    checkin_month: int
    checkin_year: int
    weekend_checkin: int


@app.post("/predict")
def predict(data: HotelInput):

    input_df = pd.DataFrame([{
        "Hotel Name": data.hotel_name,
        "Room Type": data.room_type,
        "No. of Guests": data.guests,
        "Country": data.country,
        "Booking Source": data.booking_source,
        "Stay_Duration": data.stay_duration,
        "Checkin_Month": data.checkin_month,
        "Checkin_Year": data.checkin_year,
        "Weekend_Checkin": data.weekend_checkin
    }])

    prediction = hotel_model.predict(input_df)[0]

    return {
        "predicted_price_usd": round(float(prediction), 2)
    }


# =====================================================================
# FLIGHT — new, added as /flight_predict
# =====================================================================

class FlightInput(BaseModel):
    airline: str
    source: str
    destination: str
    date_of_journey: str   # "YYYY-MM-DD"
    dep_time: str           # "HH:MM"
    arrival_time: str       # "HH:MM"
    duration: str            # e.g. "7h 30min"
    total_stops: str         # "non-stop" / "1 stop" / "2 stops" / "3 stops"


STOP_MAP = {"non-stop": 0, "1 stop": 1, "2 stops": 2, "3 stops": 3}


def duration_to_minutes(d: str) -> int:
    d = d.strip()
    hours = 0
    minutes = 0
    if "h" in d:
        hours = int(d.split("h")[0].strip())
        d = d.split("h")[1]
    if "min" in d:
        minutes = int(d.replace("min", "").strip())
    return hours * 60 + minutes


@app.post("/flight_predict")
def flight_predict(data: FlightInput):

    journey_date = pd.to_datetime(data.date_of_journey, format="%Y-%m-%d")
    dep = pd.to_datetime(data.dep_time, format="%H:%M")
    arr = pd.to_datetime(data.arrival_time, format="%H:%M")

    stops_count = STOP_MAP.get(data.total_stops)
    if stops_count is None:
        return {"error": f"Unrecognized total_stops value: {data.total_stops}"}

    input_df = pd.DataFrame([{
        "airline": data.airline,
        "Source": data.source,
        "destination": data.destination,
        "journey_day": journey_date.day,
        "journey_month": journey_date.month,
        "journey_weekday": journey_date.weekday(),
        "dep_hour": dep.hour,
        "dep_minute": dep.minute,
        "arrival_hour": arr.hour,
        "arrival_minute": arr.minute,
        "duration_mins": duration_to_minutes(data.duration),
        "stops_count": stops_count
    }])

    prediction = flight_pipeline.predict(input_df)[0]

    return {
        "predicted_price_inr": round(float(prediction), 2)
    }


# =====================================
# Run Locally
# =====================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )