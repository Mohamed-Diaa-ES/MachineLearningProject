import glob
import os
import pandas as pd

DATA_DIR = "DataSetsUsed/Delays2025"  # change to "data" if your CSVs are inside a subfolder
csv_files = sorted(glob.glob(os.path.join(DATA_DIR, "flight_delays_2025_*.csv")))
print(f"Found {len(csv_files)} files")

use_cols = [
    "Quarter", "Month", "DayofMonth", "DayOfWeek",
    "Reporting_Airline", "Origin", "OriginState",
    "Dest", "DestState",
    "CRSDepTime", "CRSArrTime", "CRSElapsedTime", "Distance",
    "Cancelled", "Diverted",
    "ArrDel15", "ArrDelay", "ArrDelayMinutes"  
]
chunks = []
for file in csv_files:
    df = pd.read_csv(file, usecols=use_cols, low_memory=False)
    
    # Keep only completed, non-diverted flights with a valid target
    df = df[(df["Cancelled"] == 0) & (df["Diverted"] == 0) & (df["ArrDel15"].notna())]
    df = df.drop(columns=["Cancelled", "Diverted"])
    
    # Sample 25,000 rows per month -> 300,000 rows total across all of 2025
    # (UN/Comment out the line below later if you want ALL rows)
    # df = df.sample(n=min(25_000, len(df)), random_state=42)
    chunks.append(df)
    print(f"Processed {os.path.basename(file)}: {len(df):,} rows")

full_df = pd.concat(chunks, ignore_index=True)

# Shrink memory usage
cat_cols = ["Reporting_Airline", "Origin", "OriginState", "Dest", "DestState"]
for col in cat_cols:
    full_df[col] = full_df[col].astype("category")

int_cols = ["Quarter", "Month", "DayofMonth", "DayOfWeek", "CRSDepTime", "CRSArrTime", "ArrDel15"]
for col in int_cols:
    full_df[col] = full_df[col].astype("int16")

for col in ["CRSElapsedTime", "Distance"]:
    full_df[col] = full_df[col].astype("float32")

full_df.to_parquet("flights_2025_clean.parquet", index=False)
# full_df.to_csv("flights_2025_clean.csv", index=False)

print(f"\nSaved {len(full_df):,} rows | RAM: {full_df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
print("\nTarget balance (ArrDel15):")
print(full_df["ArrDel15"].value_counts(normalize=True).round(4) * 100)