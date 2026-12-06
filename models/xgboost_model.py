
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load data
df = pd.read_csv("data/processed/silver_clean.csv")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Feature engineering
df["lag_1"] = df["Close"].shift(1)
df["lag_5"] = df["Close"].shift(5)
df["lag_21"] = df["Close"].shift(21)
df["lag_252"] = df["Close"].shift(252)

df["rolling_mean_5"] = df["Close"].shift(1).rolling(5).mean()
df["rolling_mean_21"] = df["Close"].shift(1).rolling(21).mean()

df["month"] = df["Date"].dt.month
df["day"] = df["Date"].dt.day
df["day_of_week"] = df["Date"].dt.dayofweek
df["year"] = df["Date"].dt.year

df = df.dropna().reset_index(drop=True)

features = [
    "lag_1",
    "lag_5",
    "lag_21",
    "lag_252",
    "rolling_mean_5",
    "rolling_mean_21",
    "month",
    "day",
    "day_of_week",
    "year"
]

X = df[features]
y = df["Close"]

# Train-test split
split = int(len(df) * 0.80)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

test_dates = df["Date"].iloc[split:]

print("XGBOOST MODEL TRAINING")
print("----------------------")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# Train model
model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("\nXGBoost model trained successfully!")

# Predictions
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
mape = np.mean(np.abs((y_test.to_numpy() - predictions) /
                      y_test.to_numpy())) * 100

print("\nXGBOOST MODEL EVALUATION")
print("------------------------")
print("MAE:", mae)
print("RMSE:", rmse)
print("MAPE:", mape, "%")

# Save forecast graph
plt.figure(figsize=(14, 6))
plt.plot(test_dates, y_test, label="Actual")
plt.plot(test_dates, predictions, label="XGBoost Forecast")

plt.title("Silver Price - XGBoost Forecast")
plt.xlabel("Date")
plt.ylabel("Silver Price")
plt.legend()
plt.tight_layout()

plt.savefig("reports/xgboost_forecast.png")

print("\nForecast graph saved!")
