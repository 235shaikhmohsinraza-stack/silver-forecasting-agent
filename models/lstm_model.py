
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Load data
df = pd.read_csv("data/processed/silver_clean.csv")
data = df["Close"].values.reshape(-1, 1)

# Train-test split
split = int(len(data) * 0.80)
train_data = data[:split]

# Scale using training data only
scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train_data)
all_scaled = scaler.transform(data)

# Create sequences
lookback = 60

X_train, y_train = [], []

for i in range(lookback, split):
    X_train.append(all_scaled[i-lookback:i, 0])
    y_train.append(all_scaled[i, 0])

X_train = np.array(X_train)
y_train = np.array(y_train)

X_train = X_train.reshape(X_train.shape[0], lookback, 1)

# Test sequences
X_test, y_test = [], []

for i in range(split, len(data)):
    X_test.append(all_scaled[i-lookback:i, 0])
    y_test.append(data[i, 0])

X_test = np.array(X_test).reshape(-1, lookback, 1)
y_test = np.array(y_test)

# Build LSTM model
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
    Dropout(0.2),
    LSTM(32),
    Dropout(0.2),
    Dense(1)
])

model.compile(optimizer="adam", loss="mean_squared_error")

# Train
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1,
    shuffle=False
)

# Predict
predictions = model.predict(X_test)

predictions = scaler.inverse_transform(predictions)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
mape = np.mean(np.abs((y_test - predictions.flatten()) / y_test)) * 100

print("\nLSTM MODEL EVALUATION")
print("---------------------")
print("MAE:", mae)
print("RMSE:", rmse)
print("MAPE:", mape, "%")

# Save model
model.save("reports/lstm_model.keras")

# Forecast graph
plt.figure(figsize=(14, 6))
plt.plot(y_test, label="Actual Silver Price")
plt.plot(predictions, label="LSTM Prediction")
plt.title("Silver Price Forecast - LSTM")
plt.xlabel("Days")
plt.ylabel("Silver Price")
plt.legend()
plt.tight_layout()
plt.savefig("reports/lstm_forecast.png")
plt.close()

print("\nLSTM model saved!")
print("Forecast graph saved!")
