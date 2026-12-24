from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.calendar_features import add_calendar_features
from src.data_audit import build_daily_calls, impute_missing_gap_synthetic


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PROCESSED_DIR = DATA_DIR / "processed"

USE_ICD_FEATURES = False

FEATURES = [
    "day_of_week",
    "month",
    "day_of_year",
    "is_weekend",
    "is_ru_holiday",
    "is_pre_holiday",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_30",
]


def prepare_series(synthetic_imputation=False):
    """Load the daily series and optionally fill only the marked February-March gap."""
    daily = build_daily_calls()
    if synthetic_imputation:
        daily = impute_missing_gap_synthetic(daily, seed=42)
    return daily


def make_features(daily):
    """Create calendar and history features. Lag and rolling calculations use only past data."""
    table = add_calendar_features(daily)
    table = table.sort_values("date").reset_index(drop=True)

    for lag in [1, 7, 14, 28]:
        table[f"lag_{lag}"] = table["calls"].shift(lag)

    table["rolling_mean_7"] = table["calls"].shift(1).rolling(7).mean()
    table["rolling_mean_30"] = table["calls"].shift(1).rolling(30).mean()
    return table


def make_split(daily):
    """Fixed split: 2020-2021 for training and available days of 2022 for testing."""
    train = daily[
        (daily["date"].dt.year.isin([2020, 2021]))
        & (daily["exclude_from_train"] == False)
        & daily["calls"].notna()
    ].copy()

    test = daily[
        (daily["date"].dt.year == 2022)
        & daily["calls"].notna()
    ].copy()

    return train, test


def seasonal_naive(history):
    """Forecast equals the value exactly seven days ago."""
    return float(history[-7])


def calculate_smape(actual, predicted):
    """Symmetric mean absolute percentage error in percent."""
    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)

    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual = actual[valid]
    predicted = predicted[valid]

    if len(actual) == 0:
        return float("nan")

    return 100 * np.mean(
        2 * np.abs(actual - predicted)
        / (np.abs(actual) + np.abs(predicted) + 1e-9)
    )


def train_random_forest(train, test):
    """Train Random Forest on past days and predict every test day."""
    combined = pd.concat([train, test], ignore_index=True)
    combined = combined.sort_values("date")
    combined = make_features(combined)

    train_features = combined[
        combined["date"].isin(train["date"])
    ].dropna(subset=FEATURES + ["calls"])
    test_features = combined[
        combined["date"].isin(test["date"])
    ].dropna(subset=FEATURES)

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        min_samples_leaf=2,
        n_jobs=-1,
    )
    model.fit(train_features[FEATURES], train_features["calls"])

    predictions = model.predict(test_features[FEATURES])
    predictions = np.maximum(predictions, 0)

    return pd.Series(
        predictions,
        index=test_features["date"],
    ).reindex(test["date"]).fillna(np.nan).to_numpy()


def evaluate(daily):
    train, test = make_split(daily)
    test_dates = test["date"].tolist()
    test_values = test.set_index("date")["calls"]

    # Seasonal Naive: add each real test value to the history after it is forecast.
    expanding_history = train.sort_values("date")["calls"].tolist()
    naive_predictions = []
    for date in test_dates:
        naive_predictions.append(seasonal_naive(expanding_history))
        expanding_history.append(float(test_values.loc[date]))

    # SARIMAX: fit once on training data, then forecast one day and append the
    # actual value before the next forecast. This is a realistic walk-forward check.
    train = train.sort_values("date")
    exog_names = ["is_weekend", "is_ru_holiday", "is_pre_holiday"]

    exog_train_table = add_calendar_features(train).set_index("date")
    exog_train = exog_train_table.reindex(train["date"])[exog_names].to_numpy()

    exog_test_table = make_features(test).set_index("date")

    sarima_model = SARIMAX(
        train["calls"].to_numpy(),
        exog=exog_train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    sarima_result = sarima_model.fit(disp=False, maxiter=100)

    sarima_predictions = []
    for date in test_dates:
        exog_today = exog_test_table.reindex([date])[exog_names].to_numpy()
        forecast = sarima_result.forecast(steps=1, exog=exog_today)
        sarima_predictions.append(max(0.0, float(forecast[0])))

        actual_today = float(test_values.loc[date])
        sarima_result = sarima_result.append(
            endog=np.array([actual_today]),
            exog=exog_today,
            refit=False,
        )

    random_forest_predictions = train_random_forest(train, test)

    predictions = pd.DataFrame({
        "date": test_dates,
        "actual": [float(test_values.loc[d]) for d in test_dates],
        "Seasonal Naive": naive_predictions,
        "SARIMA": sarima_predictions,
        "Random Forest": random_forest_predictions,
    })

    metrics = []
    for model_name in ["Seasonal Naive", "SARIMA", "Random Forest"]:
        actual = predictions["actual"]
        predicted = predictions[model_name]
        metrics.append({
            "Модель": model_name,
            "MAE": mean_absolute_error(actual, predicted),
            "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
            "sMAPE %": calculate_smape(actual, predicted),
        })

    metrics = pd.DataFrame(metrics)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(PROCESSED_DIR / "model_metrics.csv", index=False)
    predictions.to_csv(PROCESSED_DIR / "model_predictions.csv", index=False)

    summary = {
        "train_days": len(train),
        "test_days": len(test),
        "train_start": train["date"].min(),
        "train_end": train["date"].max(),
        "test_start": test["date"].min(),
        "test_end": test["date"].max(),
        "synthetic_gap": bool(daily["is_imputed"].any()),
    }
    return metrics, predictions, summary
