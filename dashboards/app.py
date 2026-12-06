
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import os

st.set_page_config(
    page_title="Silver Forecasting Agent",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Silver Commodity Price Forecasting Agent")
st.caption("AI/ML Powered Silver Price Analysis & Forecasting")

# Load data
df = pd.read_csv("data/processed/silver_clean.csv")
df["Date"] = pd.to_datetime(df["Date"])

comparison = pd.read_csv("reports/model_comparison.csv")
predictions = pd.read_csv("reports/ensemble_predictions.csv")
predictions["Date"] = pd.to_datetime(predictions["Date"])

# Metrics
best_model = comparison.loc[comparison["MAPE"].idxmin()]

col1, col2, col3, col4 = st.columns(4)

col1.metric("Historical Records", f"{len(df):,}")
col2.metric("Best Model", best_model["Model"])
col3.metric("Best MAPE", f'{best_model["MAPE"]:.2f}%')
col4.metric("Ensemble MAPE", f'{comparison.loc[comparison["Model"] == "Ensemble", "MAPE"].iloc[0]:.2f}%')

st.divider()

# Historical chart
st.subheader("Historical Silver Prices")

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=df["Date"],
    y=df["Close"],
    mode="lines",
    name="Silver Close Price"
))

fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Silver Price",
    hovermode="x unified"
)

st.plotly_chart(fig, use_container_width=True)

# Forecast chart
st.subheader("Actual vs Ensemble Forecast")

fig2 = go.Figure()

fig2.add_trace(go.Scatter(
    x=predictions["Date"],
    y=predictions["Actual"],
    name="Actual Price"
))

fig2.add_trace(go.Scatter(
    x=predictions["Date"],
    y=predictions["Ensemble"],
    name="Ensemble Forecast"
))

fig2.update_layout(
    xaxis_title="Date",
    yaxis_title="Silver Price",
    hovermode="x unified"
)

st.plotly_chart(fig2, use_container_width=True)

# Model comparison
st.subheader("Model Performance Comparison")

st.dataframe(
    comparison.sort_values("MAPE"),
    use_container_width=True,
    hide_index=True
)

fig3 = go.Figure()

fig3.add_trace(go.Bar(
    x=comparison["Model"],
    y=comparison["MAPE"],
    name="MAPE"
))

fig3.update_layout(
    title="Model MAPE Comparison",
    xaxis_title="Model",
    yaxis_title="MAPE (%)"
)

st.plotly_chart(fig3, use_container_width=True)

# Download reports
st.subheader("Download Reports")

csv = comparison.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download Model Comparison CSV",
    csv,
    "model_comparison.csv",
    "text/csv"
)

st.success("Silver Forecasting Dashboard Loaded Successfully!")
