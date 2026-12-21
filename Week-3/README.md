# Week 3 – Forecast Prices with Linear Regression

## Project
**FinanceForecaster: Algorithmic Market & Crypto Trend Engine**

## Overview
In Week 3 of my SkillMe Data Science Internship, I developed Linear Regression models to forecast the next-day closing prices of three stocks: Apple (AAPL), Microsoft (MSFT), and Tesla (TSLA).

## Tasks Completed
- Created the `next_close` target using the `shift(-1)` function.
- Selected four engineered features: `ma_20`, `ma_50`, `return_1d`, and `lag_1`.
- Handled missing values.
- Split the data into 80% training and 20% testing sets chronologically.
- Trained Linear Regression models for all three stocks.
- Generated next-day closing price predictions.
- Evaluated models using MAE and RMSE.
- Compared model performance with a naive baseline.
- Visualized actual vs predicted prices.

## Model Evaluation Results

| Stock | Model MAE | Model RMSE | Baseline MAE | Baseline RMSE |
|---|---:|---:|---:|---:|
| AAPL | 3.66 | 4.68 | 3.58 | 4.61 |
| MSFT | 7.22 | 9.33 | 7.37 | 9.44 |
| TSLA | 9.00 | 12.47 | 8.85 | 12.40 |

## Key Findings
- The Linear Regression model performed better than the naive baseline for MSFT.
- The naive baseline performed slightly better for AAPL and TSLA.
- Linear Regression did not consistently outperform the baseline.
- Chronological train-test splitting helped preserve the time order of the data.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Google Colab
- GitHub

## Conclusion
This task helped me understand time-series forecasting, Linear Regression, feature selection, chronological data splitting, and model evaluation. I also learned the importance of comparing machine learning models with a simple baseline.

**Note:** This project is for educational purposes only and is not financial advice.
