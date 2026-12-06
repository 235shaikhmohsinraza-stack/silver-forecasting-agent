
# Silver Commodity Price Forecasting Agent

An end-to-end Machine Learning project that analyzes historical silver prices and compares multiple forecasting models to predict future silver prices.

## Project Overview

This project uses historical silver market data from 2000 to 2026 and implements five forecasting models with an ensemble approach.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Statsmodels
- Facebook Prophet
- XGBoost
- TensorFlow / Keras
- Streamlit
- Plotly

## Machine Learning Models

1. ARIMA
2. SARIMA
3. Facebook Prophet
4. XGBoost
5. LSTM Neural Network
6. Ensemble Forecasting

## Model Performance

| Model | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| ARIMA | 12.576 | 21.323 | 25.07% |
| SARIMA | 12.574 | 21.319 | 25.07% |
| Prophet | 9.693 | 16.571 | 21.33% |
| XGBoost | 12.599 | 21.409 | 24.98% |
| LSTM | 18.459 | 26.034 | 42.77% |
| Ensemble | 12.283 | 21.081 | 23.95% |

Prophet achieved the lowest error among the evaluated models.

Note: These results are from the current ensemble evaluation. The models use a common test period in this comparison.

## Project Structure

```text
silver-forecasting-agent/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── arima_model.py
│   ├── sarima_model.py
│   ├── prophet_model.py
│   ├── xgboost_model.py
│   ├── lstm_model.py
│   └── ensemble_model.py
│
├── dashboards/
│   └── app.py
│
├── reports/
│   ├── model_comparison.csv
│   ├── ensemble_predictions.csv
│   └── ensemble_forecast.png
│
├── requirements.txt
└── README.md
```

## Features

- Historical silver price analysis
- Multiple ML forecasting models
- Ensemble forecasting
- Model performance comparison
- Interactive Streamlit dashboard
- Downloadable model comparison report
- Actual vs predicted price visualization

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd silver-forecasting-agent
```

Create virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the dashboard:

```bash
streamlit run dashboards/app.py
```

## Project Status

Core forecasting models, ensemble evaluation, and interactive dashboard implemented.

## Author

Mohsin Raza

Data Engineering | Machine Learning | Python | SQL | Cloud Computing

