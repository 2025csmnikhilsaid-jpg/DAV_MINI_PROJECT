"""Chronological training, evaluation, persistence, and forecasting for PowerLens."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    EVALUATION_METRICS_PATH,
    MODELS_DIR,
    TEST_PREDICTIONS_PATH,
    WEATHER_COLUMNS,
    ZONE_COLUMNS,
    ZONE_LABELS,
)
from src.features import LAG_STEPS, build_single_step_feature_row, build_zone_feature_matrix


def compute_regression_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute MAE, RMSE, R-squared, and MAPE on non-zero targets."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    r2 = float(r2_score(y_t, y_p))
    non_zero = y_t != 0
    mape = float(np.mean(np.abs((y_t[non_zero] - y_p[non_zero]) / y_t[non_zero])) * 100.0) if np.any(non_zero) else 0.0
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 6),
        "mape_pct": round(mape, 4),
    }


def chronological_split(
    X: pd.DataFrame,
    y: pd.Series,
    timestamps: pd.Series,
    test_ratio: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Split time-ordered features and targets without shuffling."""
    if not 0.05 <= test_ratio <= 0.5:
        raise ValueError("test_ratio must be between 0.05 and 0.5.")
    split_idx = int(len(X) * (1.0 - test_ratio))
    return (
        X.iloc[:split_idx].reset_index(drop=True),
        X.iloc[split_idx:].reset_index(drop=True),
        y.iloc[:split_idx].reset_index(drop=True),
        y.iloc[split_idx:].reset_index(drop=True),
        timestamps.iloc[:split_idx].reset_index(drop=True),
        timestamps.iloc[split_idx:].reset_index(drop=True),
    )


def train_zone_models(
    df_clean: pd.DataFrame,
    zone_col: str,
    test_ratio: float = 0.2,
    n_estimators: int = 80,
    max_depth: int = 16,
    random_state: int = 42,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train baseline and Random Forest models chronologically for one zone."""
    X, y, timestamps, feature_cols = build_zone_feature_matrix(df_clean, target_col=zone_col, dropna=True)
    X_train, X_test, y_train, y_test, ts_train, ts_test = chronological_split(
        X, y, timestamps, test_ratio=test_ratio
    )

    # Baseline 1: Seasonal Naive (same 10-minute slot 24 hours ago -> lag_144)
    y_pred_naive = X_test["lag_144"].to_numpy(dtype=float)

    # Baseline 2: Ridge Regression (linear baseline with feature scaling)
    ridge_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=1.0)),
        ]
    )
    ridge_pipe.fit(X_train, y_train)
    y_pred_ridge = ridge_pipe.predict(X_test)

    # Primary ML Model: Random Forest Regressor
    rf_model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=5,
        random_state=random_state,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)

    metrics = {
        "seasonal_naive_24h": compute_regression_metrics(y_test, y_pred_naive),
        "ridge_regression": compute_regression_metrics(y_test, y_pred_ridge),
        "random_forest": compute_regression_metrics(y_test, y_pred_rf),
    }

    importances = (
        pd.DataFrame({"feature": feature_cols, "importance": rf_model.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    model_bundle = {
        "zone_col": zone_col,
        "zone_label": ZONE_LABELS[zone_col],
        "model": rf_model,
        "feature_cols": feature_cols,
        "metrics": metrics,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_start": str(ts_train.min()),
        "train_end": str(ts_train.max()),
        "test_start": str(ts_test.min()),
        "test_end": str(ts_test.max()),
        "feature_importances": importances.to_dict(orient="records"),
    }

    pred_df = pd.DataFrame(
        {
            "datetime": ts_test,
            f"{zone_col}_actual": y_test.to_numpy(dtype=float),
            f"{zone_col}_naive_24h": y_pred_naive,
            f"{zone_col}_ridge": y_pred_ridge,
            f"{zone_col}_rf": y_pred_rf,
        }
    )
    return model_bundle, pred_df


def train_and_save_all_zones(
    df_clean: pd.DataFrame,
    models_dir: Path | str | None = None,
    test_predictions_path: Path | str | None = None,
    test_ratio: float = 0.2,
) -> dict[str, Any]:
    """Train, evaluate, and save forecasting models and test predictions for all three zones."""
    out_models_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    out_models_dir.mkdir(parents=True, exist_ok=True)

    preds_path = Path(test_predictions_path) if test_predictions_path is not None else TEST_PREDICTIONS_PATH
    preds_path.parent.mkdir(parents=True, exist_ok=True)

    all_metrics: dict[str, Any] = {}
    merged_preds: pd.DataFrame | None = None

    for zone_col in ZONE_COLUMNS:
        bundle, pred_df = train_zone_models(df_clean, zone_col=zone_col, test_ratio=test_ratio)
        model_path = out_models_dir / f"rf_{zone_col}.joblib"
        joblib.dump(bundle, model_path, compress=3)

        all_metrics[zone_col] = {
            "zone_label": bundle["zone_label"],
            "train_rows": bundle["train_rows"],
            "test_rows": bundle["test_rows"],
            "train_start": bundle["train_start"],
            "train_end": bundle["train_end"],
            "test_start": bundle["test_start"],
            "test_end": bundle["test_end"],
            "metrics": bundle["metrics"],
            "top_features": bundle["feature_importances"][:10],
            "model_file": model_path.name,
        }

        if merged_preds is None:
            merged_preds = pred_df
        else:
            merged_preds = merged_preds.merge(pred_df, on="datetime", how="inner")

    assert merged_preds is not None
    merged_preds.to_csv(preds_path, index=False)

    metrics_path = out_models_dir / EVALUATION_METRICS_PATH.name
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    return all_metrics


def load_zone_model_bundle(zone_col: str, models_dir: Path | str | None = None) -> dict[str, Any]:
    """Load saved Random Forest model bundle for the specified zone."""
    if zone_col not in ZONE_COLUMNS:
        raise ValueError(f"Unknown zone '{zone_col}'. Expected one of {ZONE_COLUMNS}.")
    search_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    model_path = search_dir / f"rf_{zone_col}.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model file not found: {model_path}. Run the training pipeline first."
        )
    bundle = joblib.load(model_path)
    # Single-row recursive forecasts run much faster sequentially without pool overhead
    if hasattr(bundle.get("model"), "n_jobs"):
        bundle["model"].n_jobs = 1
    return bundle


def forecast_future_horizon(
    df_clean: pd.DataFrame,
    model_bundle: dict[str, Any],
    horizon_steps: int = 144,
    step_minutes: int = 10,
) -> pd.DataFrame:
    """Recursively forecast future 10-minute demand steps for a zone.

    Uses the last observed history for lag/rolling features and a diurnal
    median weather profile computed from the trailing 14 days of history.
    """
    if horizon_steps < 1:
        raise ValueError("horizon_steps must be at least 1.")

    ordered = df_clean.sort_values("datetime").reset_index(drop=True)
    zone_col = model_bundle["zone_col"]
    feature_cols = model_bundle["feature_cols"]
    model = model_bundle["model"]
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1

    min_required = max(LAG_STEPS)
    if len(ordered) < min_required:
        raise ValueError(f"At least {min_required} historical rows are required to forecast.")

    # Trailing 14-day hourly median weather profile for future steps
    recent_tail = ordered.tail(144 * 14).copy()
    recent_tail["hour_slot"] = pd.to_datetime(recent_tail["datetime"]).dt.hour
    hourly_weather = recent_tail.groupby("hour_slot")[WEATHER_COLUMNS].median().to_dict(orient="index")
    fallback_weather = {col: float(recent_tail[col].median()) for col in WEATHER_COLUMNS}

    history_buffer = ordered[zone_col].astype(float).tolist()
    last_ts = pd.to_datetime(ordered["datetime"].iloc[-1])
    test_rmse = float(model_bundle["metrics"]["random_forest"]["rmse"])

    rows = []
    for step in range(1, horizon_steps + 1):
        next_ts = last_ts + pd.Timedelta(minutes=step_minutes * step)
        weather_dict = hourly_weather.get(next_ts.hour, fallback_weather)
        X_step = build_single_step_feature_row(
            timestamp=next_ts,
            weather_values=weather_dict,
            history_values=history_buffer,
            feature_cols=feature_cols,
        )
        pred = float(model.predict(X_step)[0])
        pred = max(pred, 0.0)
        history_buffer.append(pred)

        # Empirical residual-based uncertainty band widening gently over horizon
        half_band = 1.645 * test_rmse * np.sqrt(1.0 + (step / max(horizon_steps, 1)) * 0.5)
        rows.append(
            {
                "datetime": next_ts,
                "predicted_demand": pred,
                "lower_band": max(pred - half_band, 0.0),
                "upper_band": pred + half_band,
            }
        )

    return pd.DataFrame(rows)
