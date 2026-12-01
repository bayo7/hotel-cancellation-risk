from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
import pickle
import pandas as pd
from pydantic import BaseModel

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# The pipeline already contains the encoder and the scaler,
# so we only need the model, the decision threshold and the feature list.
with open("hotel_cancellation_model.pkl", "rb") as f:
    saved_data = pickle.load(f)
    model = saved_data["model"]
    threshold = saved_data["threshold"]
    features = saved_data["features"]

# Categories the model learned during training (used to fill the dropdowns in the form)
encoder = model.named_steps["preprocessor"].named_transformers_["cat"]
categories = {
    col: [str(c) for c in cats]
    for col, cats in zip(encoder.feature_names_in_, encoder.categories_)
}


class BookingFeatures(BaseModel):
    hotel: str
    lead_time: int
    arrival_date_month: int
    arrival_date_day_of_month: int
    stays_in_weekend_nights: int
    stays_in_week_nights: int
    adults: int
    children: int
    babies: int
    meal: str
    market_segment: str
    distribution_channel: str
    is_repeated_guest: int
    previous_cancellations: int
    previous_bookings_not_canceled: int
    reserved_room_type: str
    agent: str
    customer_type: str
    adr: float
    total_of_special_requests: int


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.get("/options")
async def options():
    return categories


@app.post("/predict")
async def predict(booking: BookingFeatures):
    input_data = pd.DataFrame([booking.model_dump()])

    # Same preparation as in the notebook
    input_data["children"] = input_data["children"].astype(float)
    if input_data.loc[0, "agent"] not in categories["agent"]:
        input_data["agent"] = "Other"          # only the 12 most frequent agents were kept
    if input_data.loc[0, "meal"] == "Undefined":
        input_data["meal"] = "SC"              # Undefined and SC both mean "no meal"

    input_data = input_data[features]          # same column order as in training

    probability = float(model.predict_proba(input_data)[0, 1])

    return {
        "cancel_probability": round(probability, 4),
        "threshold": round(threshold, 4),
        "is_risky": probability >= threshold,
    }
