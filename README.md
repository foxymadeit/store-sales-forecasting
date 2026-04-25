# Store Sales Forecasting — Time Series Analysis

A end-to-end time series forecasting project based on the [Kaggle Store Sales Competition](https://www.kaggle.com/competitions/store-sales-time-series-forecasting).

The goal is to predict sales for 1,782 unique store-product combinations (54 stores × 33 product families) 15 days into the future.

---

## Results

| Model | MAE | RMSE |
|-------|-----|------|
| Naive Forecast (baseline) | 145.2 | 510.1 |
| Linear Regression | 98.4 | 254.6 |
| **Hybrid Model (LR + XGBoost)** | **83.7** | **271.3** |

The hybrid model achieved the best MAE — a 42% improvement over the naive baseline.

---

## Project Structure

```
store-sales-forecasting/
├── notebook.ipynb       ← main notebook with full pipeline
├── README.md
└── requirements.txt
```

---

## Approach

### 1. Exploratory Data Analysis
- Visualized sales trends across multiple time scales (5 years, 1 year, 1 month)
- Identified **weekly seasonality** (Sunday = low sales day) and **annual seasonality** (Nov-Dec peak)
- Detected anomaly in April 2016 — confirmed as Ecuador earthquake via `holiday_events` dataset
- STL decomposition to separate trend, seasonality and residuals
- ACF/PACF analysis to identify significant lags (lag 7, lag 14)

### 2. Feature Engineering
- **Lag features**: lag_16, lag_21, lag_28 — chosen based on forecast horizon (15 days) to avoid target leakage. Lags 21 and 28 are multiples of 7 to preserve weekly seasonality pattern
- **Rolling features**: 7-day and 28-day rolling mean starting from lag_16
- **Calendar features**: day of week, month, year
- **Categorical encoding**: OneHotEncoding for Linear Regression, LabelEncoding for XGBoost

### 3. Hybrid Model Architecture
```
Step 1: Linear Regression → learns trend and seasonal patterns
Step 2: XGBoost → trained on LR residuals (learns non-linear patterns)
Step 3: Final prediction = LR prediction + XGBoost prediction
```

This approach separates the problem into two parts — linear structure (LR) and non-linear residuals (XGBoost).

---

## Key Insights

- **Lag features provided the biggest performance boost** — historical sales values are far more informative than calendar features alone
- **Hybrid model improved MAE but slightly worsened RMSE** — XGBoost learned residuals aggressively, amplifying errors on outlier days (holidays, anomalies)
- **Weekly seasonality dominates** — confirmed via ACF/PACF and visual analysis across multiple product families

---

## What Could Be Improved

- Add `holiday_events` and `oil` price data as exogenous features
- Hyperparameter tuning for XGBoost (`max_depth`, `min_child_weight`, `n_estimators`)
- Try LightGBM as an alternative to XGBoost
- Target Encoding for categorical features in the Linear Regression component

---

## Stack

- Python, Pandas, NumPy
- Scikit-learn (Pipeline, ColumnTransformer, LinearRegression)
- XGBoost
- Statsmodels (STL decomposition, ACF/PACF)
- Matplotlib

---

## Author

Volodymyr Samoilov — [LinkedIn](https://www.linkedin.com/in/volodymyr-samoilov) · [GitHub](https://github.com/foxymadeit)
