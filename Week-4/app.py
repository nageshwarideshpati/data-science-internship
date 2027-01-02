
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

st.set_page_config(
    page_title="FinanceForecaster",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")

TICKERS = ["AAPL", "MSFT", "TSLA"]

FEATURES = ["ma_20", "ma_50", "return_1d", "lag_1"]

st.title("FinanceForecaster")
st.subheader("Stock Market Analysis & Forecasting Dashboard")

st.warning(
    "Educational purposes only. "
    "This dashboard is not financial advice."
)

@st.cache_data
def load_data(ticker):
    df = pd.read_csv(
        f"{DATA_DIR}/{ticker}_features.csv",
        index_col=0,
        parse_dates=True
    )
    return df.sort_index()

@st.cache_resource
def load_model(ticker):
    return joblib.load(f"{MODEL_DIR}/{ticker}_model.pkl")

# Stock selection
selected_ticker = st.selectbox(
    "Select Stock",
    TICKERS
)

df = load_data(selected_ticker)
model = load_model(selected_ticker)

# Date range
start_date = df.index.min().date()
end_date = df.index.max().date()

date_range = st.date_input(
    "Select Date Range",
    value=(start_date, end_date),
    min_value=start_date,
    max_value=end_date
)

if len(date_range) == 2:
    filtered_df = df.loc[
        (df.index.date >= date_range[0]) &
        (df.index.date <= date_range[1])
    ]
else:
    filtered_df = df.copy()

# Price chart
st.header("Stock Price Analysis")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    filtered_df.index,
    filtered_df["Close"],
    label="Closing Price"
)

ax.plot(
    filtered_df.index,
    filtered_df["ma_20"],
    label="20-Day Moving Average"
)

ax.plot(
    filtered_df.index,
    filtered_df["ma_50"],
    label="50-Day Moving Average"
)

ax.set_xlabel("Date")
ax.set_ylabel("Price")
ax.legend()
ax.grid()

st.pyplot(fig)
plt.close(fig)

# Trading signals
st.header("Trading Signal Analysis")

signals = pd.to_numeric(df["signal"], errors="coerce")

bullish_count = int((signals == 1).sum())
bearish_count = int((signals == -1).sum())

latest_value = signals.iloc[-1]

if latest_value == 1:
    latest_signal = "Bullish"
elif latest_value == -1:
    latest_signal = "Bearish"
else:
    latest_signal = "None"

col1, col2, col3 = st.columns(3)

col1.metric("Bullish Signals", bullish_count)
col2.metric("Bearish Signals", bearish_count)
col3.metric("Latest Signal", latest_signal)

# Price prediction
st.header("Next-Day Price Prediction")

latest_row = df.dropna(subset=FEATURES).iloc[-1]

input_data = pd.DataFrame(
    [latest_row[FEATURES].values],
    columns=FEATURES
)

predicted_price = float(model.predict(input_data)[0])
naive_prediction = float(latest_row["Close"])

col1, col2 = st.columns(2)

col1.metric(
    "Predicted Next-Day Price",
    f"${predicted_price:.2f}"
)

col2.metric(
    "Naive Baseline Prediction",
    f"${naive_prediction:.2f}"
)

# Model performance
st.header("Week 3 Model Performance")

metrics = {
    "AAPL": (3.66, 4.68, 3.58, 4.61),
    "MSFT": (7.22, 9.33, 7.37, 9.44),
    "TSLA": (9.00, 12.47, 8.85, 12.40)
}

mae, rmse, naive_mae, naive_rmse = metrics[selected_ticker]

performance = pd.DataFrame({
    "Metric": ["MAE", "RMSE"],
    "Linear Regression": [mae, rmse],
    "Naive Baseline": [naive_mae, naive_rmse]
})

st.dataframe(performance, use_container_width=True)

st.caption(
    "Forecasts are estimates based on historical data. "
    "Actual market prices may differ."
)
