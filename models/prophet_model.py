
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load data
df = pd.read_csv("data/processed/silver_clean.csv")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date")

# Prophet requires ds and y columns
data = df[["Date", "Close"]].dropna()
data = data.rename(columns={
    "Date": "ds",
    "Close": "y"
})

# Train-test split
split = int(len(data) * 0.80)

train = data.iloc[:split]
test = data.iloc[split:]

print("PROPHET MODEL TRAINING")
print("----------------------")
print("Training data:", len(train))
print("Testing data:", len(test))

# Train Prophet model
model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=False,
    daily_seasonality=False
)

model.fit(train)

print("\nProphet model trained successfully!")

# Forecast test dates
future = test[["ds"]].copy()
forecast = model.predict(future)

predictions = forecast["yhat"].to_numpy()
actual = test["y"].to_numpy()

# Evaluation
mae = mean_absolute_error(actual, predictions)
rmse = np.sqrt(mean_squared_error(actual, predictions))
mape = np.mean(np.abs((actual - predictions) / actual)) * 100

print("\nPROPHET MODEL EVALUATION")
print("------------------------")
print("MAE:", mae)
print("RMSE:", rmse)
print("MAPE:", mape, "%")

# Save forecast graph
plt.figure(figsize=(14, 6))
plt.plot(test["ds"], actual, label="Actual")
plt.plot(test["ds"], predictions, label="Prophet Forecast")

plt.title("Silver Price - Prophet Forecast")
plt.xlabel("Date")
plt.ylabel("Silver Price")
plt.legend()
plt.tight_layout()

plt.savefig("reports/prophet_forecast.png")

print("\nForecast graph saved!")
