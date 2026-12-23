import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Flight Delay Prediction API")

# Load saved preprocessing tools and models once at startup
encoder, scaler, num_cols, cat_cols = joblib.load("../DataCleaned/prep_tools_v2.joblib")
clf_model = joblib.load("../DataCleaned/best_clf_v2.joblib")
reg_model = joblib.load("../DataCleaned/best_reg_v2.joblib")


class FlightInput(BaseModel):
    Month: int = 7
    DayofMonth: int = 15
    DayOfWeek: int = 5
    Reporting_Airline: str = "AA"
    Origin: str = "JFK"
    OriginState: str = "NY"
    Dest: str = "LAX"
    DestState: str = "CA"
    CRSElapsedTime: float = 360.0
    Distance: float = 2475.0
    DepDelay: float = 25.0
    TaxiOut: float = 22.0
    DepHour: int = 18
    ArrHour: int = 21


@app.post("/predict")
def predict_delay(flight: FlightInput):
    # Turn incoming JSON into a 1-row DataFrame
    row = pd.DataFrame([flight.model_dump()])

    # Apply the exact same scaling and encoding used during training
    X_num = scaler.transform(row[num_cols]).astype(np.float32)
    X_cat = encoder.transform(row[cat_cols]).astype(np.float32)
    X_final = np.hstack([X_num, X_cat])

    # Run classification and regression models
    pred_class = int(clf_model.predict(X_final)[0])
    delay_prob = float(clf_model.predict_proba(X_final)[0][1])
    pred_minutes = float(np.clip(reg_model.predict(X_final)[0], 0, None))

    return {
        "prediction": pred_class,
        "status": "Delayed (>= 15 min)" if pred_class == 1 else "On-Time",
        "delay_probability": round(delay_prob, 4),
        "estimated_delay_minutes": round(pred_minutes, 1),
    }