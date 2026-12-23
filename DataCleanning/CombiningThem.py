from pathlib import Path
import pandas as pd

# 1. Point to the folder containing your CSV files
folder_path = Path("DataSetsUsed/Delays2025")

# 2. Find all .csv files and read them into a list of DataFrames
csv_files = folder_path.glob("*.csv")
df_list = [pd.read_csv(file) for file in csv_files]

# 3. Combine all DataFrames into one
combined_df = pd.concat(df_list, ignore_index=True)

# 4. Export to a single CSV file (index=False avoids adding an extra row-number column)
# combined_df.to_csv("combined_output.csv", index=False)
combined_df.to_parquet("combined_output.parquet", index=False)
