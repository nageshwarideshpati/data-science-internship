# FinanceForecaster
## Stock Market Analysis & Forecasting Dashboard

### Project Overview
FinanceForecaster is a stock market analysis and forecasting dashboard developed using Python and Streamlit.

It analyzes historical stock data for AAPL, MSFT and TSLA.

### Features
- Interactive stock selection.
- Closing price visualization.
- 20-day and 50-day moving averages.
- Bullish and bearish trading signal analysis.
- Next-day stock price prediction.
- Comparison with naive baseline prediction.
- Model performance evaluation using MAE and RMSE.
- Date range selection.

### Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Joblib

### Forecasting Approach
Linear Regression is used to predict the next day's closing price.

The model uses:
- 20-day moving average
- 50-day moving average
- Daily return
- Previous day's return (lag_1)

### Project Structure
- `app.py` – Streamlit dashboard
- `data/` – Stock feature datasets
- `models/` – Trained Linear Regression models
- `requirements.txt` – Required Python libraries

### Limitations
- Analysis is limited to three stocks.
- Predictions are based on historical data.
- Market movements cannot be predicted accurately.
- Predictions are for educational purposes only and are not financial advice.

### Disclaimer
This project is developed for educational purposes only.
