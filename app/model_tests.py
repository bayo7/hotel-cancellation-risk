import pickle
import pandas as pd

# Quick check that the saved model loads and predicts outside the notebook
with open("hotel_cancellation_model.pkl", "rb") as f:
    saved_data = pickle.load(f)
    model = saved_data["model"]
    threshold = saved_data["threshold"]
    features = saved_data["features"]

print("Threshold:", round(threshold, 3))
print("Features:", features)

# Two example bookings: a typical risky one and a typical safe one
bookings = pd.DataFrame([
    {   # booked far ahead through an online agency, no special requests
        "hotel": "City Hotel", "lead_time": 250, "arrival_date_month": 7,
        "arrival_date_day_of_month": 15, "stays_in_weekend_nights": 1, "stays_in_week_nights": 2,
        "adults": 2, "children": 0.0, "babies": 0, "meal": "BB",
        "market_segment": "Online TA", "distribution_channel": "TA/TO",
        "is_repeated_guest": 0, "previous_cancellations": 1, "previous_bookings_not_canceled": 0,
        "reserved_room_type": "A", "agent": "9", "customer_type": "Transient",
        "adr": 120.0, "total_of_special_requests": 0,
    },
    {   # booked shortly before arrival, repeated guest with special requests
        "hotel": "Resort Hotel", "lead_time": 5, "arrival_date_month": 3,
        "arrival_date_day_of_month": 10, "stays_in_weekend_nights": 2, "stays_in_week_nights": 3,
        "adults": 2, "children": 1.0, "babies": 0, "meal": "HB",
        "market_segment": "Direct", "distribution_channel": "Direct",
        "is_repeated_guest": 1, "previous_cancellations": 0, "previous_bookings_not_canceled": 3,
        "reserved_room_type": "D", "agent": "0", "customer_type": "Transient",
        "adr": 90.0, "total_of_special_requests": 2,
    },
])[features]

probabilities = model.predict_proba(bookings)[:, 1]
for name, p in zip(["Risky example", "Safe example"], probabilities):
    print(f"{name}: {p:.1%} -> {'HIGH RISK' if p >= threshold else 'low risk'}")
