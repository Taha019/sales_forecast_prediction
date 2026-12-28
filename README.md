# Sales Forecast Prediction

A time-series sales forecasting project implemented in a Jupyter notebook. The project compares XGBoost lag-based forecasting and Meta Prophet forecasting using daily aggregated sales data.

## Dataset

`train.csv` contains historical retail order data, including:

- Order date
- Sales amount
- Customer and product details
- Region, category, and shipping information

The main target used for forecasting is `Sales`, aggregated by `Order Date`.

## Notebook Workflow

`Sales_Forecast_Prediction.ipynb` performs the following steps:

1. Loads `train.csv` with pandas.
2. Converts `Order Date` to datetime format.
3. Aggregates sales by date and sorts the data chronologically.
4. Creates five lagged sales features.
5. Splits the data chronologically into training and test sets.
6. Trains an XGBoost regression model.
7. Trains a Prophet time-series model.
8. Compares actual and forecasted sales with RMSE and R² metrics.
9. Visualizes sales trends and forecasts with matplotlib and seaborn.

## Models

### XGBoost

The lag-based XGBoost model uses the previous five daily sales values as predictors:

- `lag_1` through `lag_5`
- Objective: squared error regression
- Chronological train/test split: 80% / 20%

### Prophet

The Prophet model uses the daily sales series in its required format:

- `ds`: order date
- `y`: aggregated sales

It enables yearly and weekly seasonality.

## Evaluation Metrics

- **RMSE:** Root Mean Squared Error
- **R²:** Coefficient of determination

Lower RMSE and higher R² indicate better predictive performance.

## Requirements

Install the main Python dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost prophet jupyter
```

## Usage

From the project directory, start Jupyter:

```bash
jupyter notebook
```

Then open `Sales_Forecast_Prediction.ipynb` and run the cells from top to bottom.

> The notebook assumes `train.csv` is in the same directory as the notebook.

## Project Files

- `Sales_Forecast_Prediction.ipynb` — data preparation, modeling, evaluation, and visualization
- `train.csv` — historical retail sales dataset
- `README.md` — project documentation
