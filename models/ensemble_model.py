
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from xgboost import XGBRegressor

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# 1. Load data
df = pd.read_csv("data/processed/silver_clean.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

prices = df["Close"].values.astype(float)
dates = df["Date"]

split = int(len(df) * 0.80)

train = prices[:split]
actual = prices[split:]
test_dates = dates.iloc[split:]

print("ENSEMBLE FORECASTING")
print("--------------------")
print("Training rows:", len(train))
print("Testing rows:", len(actual))


# 2. ARIMA
print("\nTraining ARIMA...")

arima = ARIMA(train, order=(1, 1, 2)).fit()
arima_pred = arima.forecast(steps=len(actual))


# 3. SARIMA
print("Training SARIMA...")

sarima = SARIMAX(
    train,
    order=(1, 1, 1),
    seasonal_order=(1, 0, 1, 5),
    enforce_stationarity=False,
    enforce_invertibility=False
).fit(disp=False)

sarima_pred = sarima.forecast(steps=len(actual))


# 4. Prophet
print("Training Prophet...")

prophet_train = pd.DataFrame({
    "ds": dates.iloc[:split].values,
    "y": train
})

prophet = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=False,
    daily_seasonality=False
)

prophet.fit(prophet_train)

future = pd.DataFrame({
    "ds": test_dates.values
})

prophet_pred = prophet.predict(future)["yhat"].values


# 5. XGBoost - Recursive forecasting
print("Training XGBoost...")

xgb_df = df.copy()

xgb_df["lag_1"] = xgb_df["Close"].shift(1)
xgb_df["lag_5"] = xgb_df["Close"].shift(5)
xgb_df["lag_21"] = xgb_df["Close"].shift(21)
xgb_df["lag_252"] = xgb_df["Close"].shift(252)

xgb_df["rolling_mean_5"] = xgb_df["Close"].shift(1).rolling(5).mean()
xgb_df["rolling_mean_21"] = xgb_df["Close"].shift(1).rolling(21).mean()

xgb_df["month"] = xgb_df["Date"].dt.month
xgb_df["day"] = xgb_df["Date"].dt.day
xgb_df["day_of_week"] = xgb_df["Date"].dt.day_of_week
xgb_df["year"] = xgb_df["Date"].dt.year

features = [
    "lag_1", "lag_5", "lag_21", "lag_252",
    "rolling_mean_5", "rolling_mean_21",
    "month", "day", "day_of_week", "year"
]

xgb_data = xgb_df.dropna().reset_index(drop=True)

xgb_train = xgb_data[xgb_data["Date"] < dates.iloc[split]]

xgb_model = XGBRegressor(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)

xgb_model.fit(xgb_train[features], xgb_train["Close"])

history = list(train)
xgb_pred = []

for i in range(len(actual)):
    current_date = test_dates.iloc[i]

    row = {
        "lag_1": history[-1],
        "lag_5": history[-5],
        "lag_21": history[-21],
        "lag_252": history[-252],
        "rolling_mean_5": np.mean(history[-5:]),
        "rolling_mean_21": np.mean(history[-21:]),
        "month": current_date.month,
        "day": current_date.day,
        "day_of_week": current_date.day_of_week,
        "year": current_date.year
    }

    prediction = xgb_model.predict(
        pd.DataFrame([row])[features]
    )[0]

    xgb_pred.append(prediction)
    history.append(prediction)


# 6. LSTM - Recursive forecasting
print("Training LSTM...")

scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train.reshape(-1, 1))

lookback = 60

X_train = []
y_train = []

for i in range(lookback, len(train_scaled)):
    X_train.append(train_scaled[i-lookback:i, 0])
    y_train.append(train_scaled[i, 0])

X_train = np.array(X_train).reshape(-1, lookback, 1)
y_train = np.array(y_train)

lstm_model = Sequential([
    Input(shape=(lookback, 1)),
    LSTM(64, return_sequences=True),
    Dropout(0.2),
    LSTM(32),
    Dropout(0.2),
    Dense(1)
])

lstm_model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

lstm_model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stop],
    shuffle=False,
    verbose=1
)

lstm_history = list(train_scaled.flatten())
lstm_pred = []

for i in range(len(actual)):
    sequence = np.array(
        lstm_history[-lookback:]
    ).reshape(1, lookback, 1)

    prediction = lstm_model.predict(
        sequence, verbose=0
    )[0, 0]

    lstm_pred.append(prediction)
    lstm_history.append(prediction)

lstm_pred = scaler.inverse_transform(
    np.array(lstm_pred).reshape(-1, 1)
).flatten()


# 7. Combine all predictions
predictions = pd.DataFrame({
    "Actual": actual,
    "ARIMA": np.array(arima_pred),
    "SARIMA": np.array(sarima_pred),
    "Prophet": prophet_pred,
    "XGBoost": xgb_pred,
    "LSTM": lstm_pred
})

# Equal-weight ensemble
model_columns = [
    "ARIMA", "SARIMA", "Prophet", "XGBoost", "LSTM"
]

predictions["Ensemble"] = predictions[model_columns].mean(axis=1)


# 8. Evaluation
print("\nMODEL COMPARISON")
print("----------------")

results = []

for name in model_columns + ["Ensemble"]:
    mae = mean_absolute_error(
        predictions["Actual"], predictions[name]
    )

    rmse = np.sqrt(mean_squared_error(
        predictions["Actual"], predictions[name]
    ))

    mape = np.mean(
        np.abs(
            (predictions["Actual"] - predictions[name])
            / predictions["Actual"]
        )
    ) * 100

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    })

    print(
        f"{name}: MAE={mae:.3f}, "
        f"RMSE={rmse:.3f}, MAPE={mape:.2f}%"
    )


# 9. Save results
os.makedirs("reports", exist_ok=True)

pd.DataFrame(results).to_csv(
    "reports/model_comparison.csv",
    index=False
)

predictions.insert(0, "Date", test_dates.values)

predictions.to_csv(
    "reports/ensemble_predictions.csv",
    index=False
)


# 10. Forecast graph
plt.figure(figsize=(15, 7))

plt.plot(
    predictions["Date"],
    predictions["Actual"],
    label="Actual Silver Price"
)

plt.plot(
    predictions["Date"],
    predictions["Ensemble"],
    label="Ensemble Forecast"
)

plt.title("Silver Price - Ensemble Forecast")
plt.xlabel("Date")
plt.ylabel("Silver Price")
plt.legend()
plt.tight_layout()

plt.savefig("reports/ensemble_forecast.png")
plt.close()

print("\nENSEMBLE MODEL COMPLETED!")
print("Comparison saved: reports/model_comparison.csv")
print("Predictions saved: reports/ensemble_predictions.csv")
print("Graph saved: reports/ensemble_forecast.png")
