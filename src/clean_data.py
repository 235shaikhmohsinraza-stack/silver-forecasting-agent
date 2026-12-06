import pandas as pd
from pathlib import Path

input_file = Path("data/raw/silver_futures_daily.csv")
output_file = Path("data/processed/silver_clean.csv")

output_file.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(input_file, header=[0, 1])

# Remove extra header row
df = df.iloc[1:].copy()

# Rename columns
df.columns = ["Date"] + [
    col[0] for col in df.columns[1:]
]

# Convert data types
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

for col in df.columns:
    if col != "Date":
        df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["Date", "Close"])
df = df.sort_values("Date")

df.to_csv(output_file, index=False)

print("Cleaning completed!")
print(df.info())
print(df.head())
print("Saved:", output_file)
