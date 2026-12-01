# Hotel Booking Cancellation Risk

An end-to-end machine learning project that predicts whether a hotel booking will be canceled, served through a FastAPI web app that helps a hotel decide which rooms are safe to overbook.

![App preview](images/preview.png)

The main focus of the project is building a model that would **actually work in production**. Many public notebooks on this dataset report 95%+ scores, but most of that comes from data leakage: columns that are only known after the guest arrives or cancels. This project identifies and removes those columns, and ends up with a lower but honest score.

## Results

| | Value |
|---|---|
| Final model | XGBoost (tuned, 400 trees) |
| Test ROC-AUC | **0.828** |
| Decision threshold | 0.753 |
| Precision (canceled) | **0.87** |
| Recall (canceled) | 0.21 |

**Business scenario: overbooking.** A false alarm means a guest who actually arrives may not get a room, which is much more costly than a missed cancellation (an empty room). So the threshold was chosen for high precision: when the model says "this booking will be canceled", it is right about 87% of the time, and it safely flags about one in five cancellations.

## Data leakage analysis

The most important part of the project. Each removed column was checked with one question: *"Would I know this value at the moment a new booking is made?"*

| Column | Why it was removed |
|---|---|
| `reservation_status`, `reservation_status_date` | Directly contain the outcome (Canceled / Check-Out). |
| `assigned_room_type` | Assigned at check-in. Canceled guests never check in, so it stays equal to the reserved type. |
| `booking_changes`, `days_in_waiting_list` | Change after the booking is created, so their final value is not known at booking time. |
| `required_car_parking_spaces` | **0% cancellation** among ~7,250 bookings that requested parking, which is statistically implausible. Parking is most likely recorded on arrival. |
| `country` | See below. |
| `deposit_type` | "Non Refund" bookings show a counterintuitive ~95% cancellation rate. An ablation test showed the column adds no measurable value (CV AUC 0.8889 → 0.8877), so it was removed. |

### The `country` column

After the obvious leaks were removed, `country_PRT` (Portugal, where the hotels are located) was still the model's most important feature by far. Removing `country` dropped CV AUC from **0.888 to 0.828**, so the question was whether this signal is real.

The share of PRT bookings was compared between canceled and non-canceled bookings inside each market segment (full dataset):

| Market segment | PRT share, not canceled | PRT share, canceled |
|---|---|---|
| Offline TA/TO | 21% | **98%** |
| Groups | 25% | **96%** |
| Corporate | 75% | 95% |
| Aviation | 34% | 81% |
| Direct | 44% | 61% |
| Online TA | 18% | 26% |

Tour operators and groups mostly bring foreign guests, so a ~98% Portuguese share among their *canceled* bookings is not a plausible nationality effect. It fits a simpler explanation: country defaults to PRT when the booking is created and is corrected at check-in. Canceled guests never check in, so their records keep the default. The pattern is much weaker for Online TA, where guests most likely enter their own country.

This cannot be confirmed without the data owner, but keeping the column would likely make the model learn *"did the guest arrive?"* instead of a booking-time signal. It was removed, accepting the lower score.

## Process

1. **Cleaning.** Removed duplicates (~34k rows), invalid daily rates (one negative, one 5400 vs. a next-highest of ~510), bookings with no guests and bookings with zero nights. High-cardinality `agent` was reduced to the 12 most frequent agents + "Other", chosen by booking count rather than cancellation rate to avoid target leakage. `arrival_date_year` was dropped because a production model would only see years it was never trained on.
2. **EDA.** Strongest signals: `lead_time` (median 79 vs. 37 days for canceled vs. kept bookings), `total_of_special_requests` (cancellation rate drops from 34% with no requests to 6% with five) and previous cancellations.
3. **Model comparison.** Ten classifiers trained in the same scikit-learn pipeline (`ColumnTransformer` + `OneHotEncoder` + `StandardScaler`):

   | Model | ROC-AUC (holdout) |
   |---|---|
   | XGBoost | 0.885 |
   | LightGBM | 0.883 |
   | Random Forest | 0.883 |
   | Gradient Boosting | 0.865 |
   | AdaBoost | 0.824 |
   | Logistic Regression (baseline) | 0.822 |
   | Linear SVM | 0.820 |
   | KNN | 0.801 |
   | Decision Tree | 0.716 |
   | Naive Bayes | 0.710 |

   *These scores were measured before `country` and `deposit_type` were removed.*

4. **Validation and tuning.** The top four models were compared with 5-fold stratified cross-validation; XGBoost and LightGBM were statistically tied. Both were tuned with `RandomizedSearchCV` and still tied (0.8889 vs. 0.8890), so XGBoost was chosen on production criteria: ~4× faster predictions and fewer trees.
5. **Threshold selection.** Chosen on out-of-fold training predictions (not on the test set) for a precision target of 0.85. The test set confirmed it (precision 0.87).
6. **Explainability.** SHAP was used to inspect the model, which is how the `country` problem was discovered.
7. **Negative results.** Engineered features (price per person, family flag, cancellation ratio, weekend ratio) and retuning on the final feature set did not improve CV AUC beyond the standard deviation, so the simpler model was kept.

## Web app

The FastAPI app loads the saved pipeline, so preprocessing happens automatically. The form asks for arrival and departure dates, and the page derives the model's features from them (weekend/weekday nights, arrival month and day, lead time).

Results are shown in three levels:

- **High risk** (≥ 75%, the model's threshold): the room can be considered for overbooking.
- **Moderate risk** (40–75%): not enough to overbook, but worth a reminder email.
- **Low risk** (< 40%): no action needed.

The 40% boundary is a UI choice, not part of the model.

## Run it locally

The model was trained with **Python 3.13, scikit-learn 1.6.1 and XGBoost 3.4.1**. A pickled model should be loaded with the same library versions.

```bash
pip install -r requirements.txt
cd app
python model_tests.py          # quick check that the model loads and predicts
uvicorn app:app --reload
```

Then open http://127.0.0.1:8000.

To run the notebook, download `hotel_bookings.csv` from [Kaggle: Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) and place it in the `notebooks/` folder.

## Project structure

```
├── notebooks/
│   └── hotel_cancellation_analysis.ipynb   # cleaning, EDA, leakage analysis, modeling
├── app/
│   ├── app.py                               # FastAPI app
│   ├── templates/index.html                 # web interface
│   ├── model_tests.py                       # sanity check for the saved model
│   └── hotel_cancellation_model.pkl         # trained pipeline + threshold
├── images/preview.png
└── requirements.txt
```

## Future work

- Add arrival day of week as a feature (needs the year for the calculation, without feeding the year itself to the model).
- Confirm the `country` hypothesis with the data owner; if country can be captured reliably at booking time, it could be added back.

## Data

Antonio, N., de Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets.* Data in Brief, 22, 41–49.
