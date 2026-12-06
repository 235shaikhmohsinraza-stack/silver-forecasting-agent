
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load data
df = pd.read_csv("data/processed/silver_clean.csv")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date")
df = df.set_index("Date")

silver = df["Close"].dropna()

# Train-test split
split = int(len(silver) * 0.80)

train = silver.iloc[:split].to_numpy()
test = silver.iloc[split:].to_numpy()

print("SARIMA MODEL TRAINING")
print("---------------------")
print("Training data:", len(train))
print("Testing data:", len(test))

# Train SARIMA model
model = SARIMAX(
    train,
    order=(1, 1, 1),
    seasonal_order=(1, 0, 1, 5),
    enforce_stationarity=False,
    enforce_invertibility=False
)

results = model.fit(disp=False)

print("\nModel trained successfully!")
print("AIC:", results.aic)

# Forecast
forecast = np.asarray(results.forecast(steps=len(test)))

# Evaluation
mae = mean_absolute_error(test, forecast)
rmse = np.sqrt(mean_squared_error(test, forecast))
mape = np.mean(np.abs((test - forecast) / test)) * 100

print("\nSARIMA MODEL EVALUATION")
print("-----------------------")
print("MAE:", mae)
print("RMSE:", rmse)
print("MAPE:", mape, "%")

# Save forecast graph
plt.figure(figsize=(14, 6))
plt.plot(test, label="Actual")
plt.plot(forecast, label="SARIMA Forecast")
plt.title("Silver Price - SARIMA Forecast")
plt.xlabel("Test Observations")
plt.ylabel("Silver Price")
plt.legend()
plt.tight_layout()

plt.savefig("reports/sarima_forecast.png")

print("\nForecast graph saved!")
