import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

FEATURES = ["Close", "MA50", "Volume"]  # same order as in training
STEPS, DAYS = 60, 7

st.set_page_config(page_title="Stock Prediction Bi-LSTM", layout="wide")
st.title("📈 Stock Price Forecast: Bi-LSTM (7 days)")
st.warning("Learning project only. Not financial advice. The model was trained on AAPL data.")


@st.cache_resource
def load_bilstm():
    return load_model("bilstm_7day.h5", compile=False)


@st.cache_data(ttl=3600)
def get_data(ticker):
    df = yf.download(ticker, period="2y", progress=False, auto_adjust=True)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df["MA50"] = df["Close"].rolling(50).mean()
    return df[FEATURES].dropna()


def forecast(model, df):
    window = df.tail(302)  # same number of rows the training scaler saw
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(window.to_numpy())
    output = model.predict(scaled[-STEPS:][np.newaxis], verbose=0)[0]  # all 7 days at once
    low, high = scaler.data_min_[0], scaler.data_max_[0]  # Close column
    return output * (high - low) + low


model = load_bilstm()
ticker = st.text_input("Stock ticker (e.g. AAPL, RELIANCE.NS, TCS.NS)", "AAPL").strip().upper()

if st.button("Predict Next 7 Days"):
    try:
        with st.spinner("Downloading data..."):
            df = get_data(ticker)
    except Exception as error:
        st.error(f"Could not download data: {error}")
        st.stop()
    if len(df) < STEPS:
        st.error("Invalid ticker or not enough price history. Try again later if the ticker is correct.")
        st.stop()

    prices = forecast(model, df)
    last_close = float(df["Close"].iloc[-1])
    dates = pd.bdate_range(df.index[-1] + pd.offsets.BDay(1), periods=DAYS)

    st.metric("Last close", f"{last_close:,.2f}")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index[-STEPS:], y=df["Close"].tail(STEPS), name="Last 60 days"))
    fig.add_trace(go.Scatter(x=dates, y=prices, name="Forecast", mode="lines+markers"))
    st.plotly_chart(fig, use_container_width=True)
    st.table(pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Predicted close": prices.round(2),
        "Change from last close": [f"{(p / last_close - 1) * 100:+.1f}%" for p in prices],
    }))
    st.caption("Dates skip weekends but not market holidays.")
