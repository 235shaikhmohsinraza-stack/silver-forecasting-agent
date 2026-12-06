import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

df = pd.read_csv("data/processed/silver_clean.csv")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date")

Path("reports").mkdir(exist_ok=True)

# Historical Silver Price
plt.figure(figsize=(14, 6))
plt.plot(df["Date"], df["Close"])
plt.title("Historical Silver Futures Price")
plt.xlabel("Date")
plt.ylabel("Silver Price (USD)")
plt.grid(True)
plt.tight_layout()
plt.savefig("reports/silver_price_history.png")
plt.show()

# Moving Average
df["MA_30"] = df["Close"].rolling(30).mean()
df["MA_90"] = df["Close"].rolling(90).mean()

plt.figure(figsize=(14, 6))
plt.plot(df["Date"], df["Close"], label="Daily Price")
plt.plot(df["Date"], df["MA_30"], label="30 Day Average")
plt.plot(df["Date"], df["MA_90"], label="90 Day Average")

plt.title("Silver Price Moving Averages")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("reports/silver_moving_average.png")
plt.show()

print("EDA completed!")
print(df[["Close", "MA_30", "MA_90"]].describe())
