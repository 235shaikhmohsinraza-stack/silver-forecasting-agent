import pandas as pd

df = pd.read_csv("data/processed/silver_clean.csv")

df["Date"] = pd.to_datetime(df["Date"])

print("\n===== SILVER DATA ANALYSIS =====")

print("\nDate Range:")
print(df["Date"].min(), "to", df["Date"].max())

print("\nPrice Statistics:")
print(df["Close"].describe())

print("\nHighest Silver Price:")
print(df["Close"].max())

print("\nLowest Silver Price:")
print(df["Close"].min())

print("\nAverage Silver Price:")
print(df["Close"].mean())

print("\nMissing Values:")
print(df.isnull().sum())

