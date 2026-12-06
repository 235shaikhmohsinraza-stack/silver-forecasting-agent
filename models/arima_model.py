from statsmodels.stats.diagnostic import acorr_ljungbox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load dataset
df = pd.read_csv("data/processed/silver_clean.csv")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date")
df = df.set_index("Date")

silver = df["Close"].dropna()

# Train-Test Split
split = int(len(silver) * 0.80)

train = silver.iloc[:split]
test = silver.iloc[split:]

print("Training rows:", len(train))
print("Testing rows:", len(test))

# Use numerical arrays to avoid irregular date index issue
train_values = train.to_numpy()
test_values = test.to_numpy()

# Find best converged ARIMA model
best_aic = float("inf")
best_order = None
best_model = None

for p in range(3):
    for q in range(3):
        try:
            model = ARIMA(
                train_values,
                order=(p, 1, q)
            )

            fitted = model.fit()

            converged = fitted.mle_retvals.get(
                "converged", True
            )

            print(
                f"ARIMA({p},1,{q}) - "
                f"AIC: {fitted.aic:.2f} - "
                f"Converged: {converged}"
            )

            if converged and fitted.aic < best_aic:
                best_aic = fitted.aic
                best_order = (p, 1, q)
                best_model = fitted

        except Exception as e:
            print(f"Model failed: {e}")

if best_model is None:
    raise RuntimeError("No converged ARIMA model found!")

# Forecast
forecast = best_model.forecast(
    steps=len(test_values)
)

forecast = np.asarray(forecast)

# Evaluation
mae = mean_absolute_error(test_values, forecast)

rmse = np.sqrt(
    mean_squared_error(test_values, forecast)
)

mape = np.mean(
    np.abs((test_values - forecast) / test_values)
) * 100

print("\n----- BEST ARIMA MODEL -----")
print("Best Order:", best_order)
print("Best AIC:", best_aic)

print("\n----- MODEL EVALUATION -----")
print("MAE:", mae)
print("RMSE:", rmse)
print("MAPE:", mape, "%")

# Forecast Visualization
plt.figure(figsize=(14, 6))

plt.plot(train.index, train_values, label="Training Data")
plt.plot(test.index, test_values, label="Actual Silver Price")
plt.plot(test.index, forecast, label="ARIMA Forecast")

plt.title("Silver Price - ARIMA Forecast")
plt.xlabel("Date")
plt.ylabel("Silver Price")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("reports/arima_forecast.png")

print("\nForecast graph saved successfully!")
# Residual Diagnostics

residuals = best_model.resid

# 1. Residual Plot
plt.figure(figsize=(12, 5))
plt.plot(residuals)
plt.title("ARIMA Residuals")
plt.xlabel("Observations")
plt.ylabel("Residuals")
plt.grid(True)
plt.tight_layout()
plt.savefig("reports/arima_residuals.png")

# 2. Residual Distribution
plt.figure(figsize=(10, 5))
plt.hist(residuals, bins=50)
plt.title("Residual Distribution")
plt.xlabel("Residual Value")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("reports/arima_residual_distribution.png")

# 3. Ljung-Box Test
ljung_box = acorr_ljungbox(
    residuals,
    lags=[10, 20],
    return_df=True
)

print("\n----- LJUNG-BOX TEST -----")
print(ljung_box)

print("\nResidual diagnostic graphs saved!")
