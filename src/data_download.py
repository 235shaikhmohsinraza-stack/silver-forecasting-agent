
import yfinance as yf
from pathlib import Path

DATA_DIR = Path("data/raw")
DATA_DIR.mkdir(parents=True, exist_ok=True)

print("Downloading Silver Futures Data...")

data = yf.download(
    "SI=F",
    period="max",
    interval="1d",
    progress=False
)

if data.empty:
    print("Download failed. Check internet connection.")
else:
    file_path = DATA_DIR / "silver_futures_daily.csv"
    data.to_csv(file_path)
    print("Download successful!")
    print("Total rows:", len(data))
    print("Saved:", file_path)
