# 📈 Stock Price Forecast: Bi-LSTM (7 days)

A learning project that forecasts the next 7 closing prices with a Bidirectional LSTM.

🔗 **Live Demo:** https://stock-prediction-dvs5wejpqephcuyyjjlfcu.streamlit.app/

⚠️ **Not financial advice.**

## ✨ Features
- Enter a stock ticker and download recent price history from Yahoo Finance
- Forecast the next 7 closing prices
- Chart of the last 60 days with the forecast
- Table of predicted prices and change from the last close

## 🧠 Model
- Bidirectional LSTM followed by two LSTM layers, with dropout
- Input: 60 days of Close, 50-day moving average and Volume
- Output: 7 closing prices at once
- Trained on 2 years of AAPL data (notebook: `dlphase3.ipynb`)

## 🛠️ Tech Stack
Python · TensorFlow / Keras · Streamlit · yfinance · scikit-learn · Plotly

## 📁 Files
| File | Description |
|---|---|
| `app.py` | Streamlit app |
| `bilstm_7day.h5` | Trained model |
| `dlphase3.ipynb` | Training notebook |
| `requirements.txt` | Dependencies |
| `runtime.txt` | Python version |

## 🚀 Run Locally
```bash
git clone https://github.com/gojurravitejaravi-oss/stock-prediction.git
cd stock-prediction
pip install -r requirements.txt
streamlit run app.py
```

## ⚠️ Limitations
- Trained on one stock and a small dataset (236 sequences)
- Forecast accuracy has not been compared with a simple baseline such as "price stays the same"
- The price scaler was not saved from training, so the app refits it on the latest data
- Other tickers are experimental
- Forecast dates skip weekends but not market holidays
- 📊 **Evaluation:** In a backtest on 10 US stocks (2013–2018), the model's average 7-day forecast error was 5.6%, versus 2.2% for a "price stays the same" baseline. See [results](stock_evaluation_results.pdf).

##
