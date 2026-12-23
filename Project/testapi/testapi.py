import pandas as pd
import requests

URL = "http://127.0.0.1:8000/predict"

# Load real 2025 flights and compute DepHour / ArrHour
df = pd.read_parquet("../DataCleaned/AfterCleanning.parquet")
df["DepHour"] = (df["CRSDepTime"] // 100) % 24
df["ArrHour"] = (df["CRSArrTime"] // 100) % 24

# Grab 3 real examples: 1 on-time, 1 borderline (high TaxiOut), 1 heavily delayed
samples = pd.concat([
    df[df["ArrDel15"] == 0].sample(1),
    df[(df["DepDelay"].between(-2, 10)) & (df["TaxiOut"] >= 30)].sample(1),
    df[df["ArrDelayMinutes"] >= 45].sample(1),
])

feature_cols = [
    "Month", "DayofMonth", "DayOfWeek", "Reporting_Airline",
    "Origin", "OriginState", "Dest", "DestState",
    "CRSElapsedTime", "Distance", "DepDelay", "TaxiOut", "DepHour", "ArrHour"
]

for _, row in samples.iterrows():
    payload = {
        k: (int(row[k]) if k in ["Month", "DayofMonth", "DayOfWeek", "DepHour", "ArrHour"]
            else float(row[k]) if k in ["CRSElapsedTime", "Distance", "DepDelay", "TaxiOut"]
            else str(row[k]))
        for k in feature_cols
    }

    res = requests.post(URL, json=payload).json()

    print(f"Flight: {payload['Reporting_Airline']} {payload['Origin']} -> {payload['Dest']} "
          f"(DepDelay: {payload['DepDelay']}m, TaxiOut: {payload['TaxiOut']}m)")
    print(f"  API Predicted : {res['status']} | Prob: {res['delay_probability']:.2%} | Est: {res['estimated_delay_minutes']} min")
    print(f"  Actual Result : {'Delayed (>= 15 min)' if row['ArrDel15'] == 1 else 'On-Time'} | Actual: {row['ArrDelayMinutes']:.1f} min\n")