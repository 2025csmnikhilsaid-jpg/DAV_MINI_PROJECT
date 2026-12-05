"""Leak-free feature engineering shared across training, evaluation, and forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import WEATHER_COLUMNS, ZONE_COLUMNS

LAG_STEPS = [1, 2, 3, 6, 12, 144, 1008]
ROLLING_WINDOWS = [6, 36, 144]


def add_cyclical_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create cyclical calendar encodings from the datetime column."""
    out = pd.DataFrame(index=df.index)
    dt = pd.to_datetime(df["datetime"])

    hour_fraction = dt.dt.hour + dt.dt.minute / 60.0
    day_of_week = dt.dt.day_of_week
    month = dt.dt.month

    out["hour"] = dt.dt.hour.astype(float)
    out["minute"] = dt.dt.minute.astype(float)
    out["day_of_week"] = day_of_week.astype(float)
    out["month"] = month.astype(float)
    out["is_weekend_int"] = (day_of_week >= 5).astype(float)

    out["hour_sin"] = np.sin(2.0 * np.pi * hour_fraction / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour_fraction / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * day_of_week / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * day_of_week / 7.0)
    out["month_sin"] = np.sin(2.0 * np.pi * (month - 1) / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * (month - 1) / 12.0)
    return out


def build_zone_feature_matrix(
    df: pd.DataFrame,
    target_col: str,
    dropna: bool = True,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """Build strictly leak-free features for a single target zone.

    All lag and rolling statistics are computed on shifted past values so that
    no information at or after timestamp t enters the feature row for t.
    """
    if target_col not in ZONE_COLUMNS:
        raise ValueError(f"Unsupported target zone '{target_col}'. Expected one of {ZONE_COLUMNS}.")

    ordered = df.sort_values("datetime").reset_index(drop=True)
    time_feats = add_cyclical_time_features(ordered)
    weather_feats = ordered[WEATHER_COLUMNS].astype(float)

    shifted_target = ordered[target_col].astype(float).shift(1)
    lag_dict: dict[str, pd.Series] = {}
    for lag in LAG_STEPS:
        lag_dict[f"lag_{lag}"] = ordered[target_col].astype(float).shift(lag)

    rolling_dict: dict[str, pd.Series] = {}
    for window in ROLLING_WINDOWS:
        # Shifted by 1 prior to rolling so target[t] never leaks into row t
        roll = shifted_target.rolling(window=window, min_periods=window)
        rolling_dict[f"rolling_mean_{window}"] = roll.mean()
        rolling_dict[f"rolling_std_{window}"] = roll.std().fillna(0.0)

    features = pd.concat(
        [time_feats, weather_feats, pd.DataFrame(lag_dict), pd.DataFrame(rolling_dict)],
        axis=1,
    )
    target = ordered[target_col].astype(float)
    timestamps = pd.to_datetime(ordered["datetime"])

    if dropna:
        valid_mask = features.notna().all(axis=1) & target.notna()
        features = features.loc[valid_mask].reset_index(drop=True)
        target = target.loc[valid_mask].reset_index(drop=True)
        timestamps = timestamps.loc[valid_mask].reset_index(drop=True)

    feature_cols = list(features.columns)
    return features, target, timestamps, feature_cols


def build_single_step_feature_row(
    timestamp: pd.Timestamp,
    weather_values: dict[str, float],
    history_values: list[float],
    feature_cols: list[str],
) -> pd.DataFrame:
    """Construct a single feature row for recursive future forecasting.

    history_values contains chronological past observations ending at t - 1.
    """
    hour_fraction = timestamp.hour + timestamp.minute / 60.0
    day_of_week = timestamp.day_of_week
    month = timestamp.month

    row: dict[str, float] = {
        "hour": float(timestamp.hour),
        "minute": float(timestamp.minute),
        "day_of_week": float(day_of_week),
        "month": float(month),
        "is_weekend_int": float(day_of_week >= 5),
        "hour_sin": float(np.sin(2.0 * np.pi * hour_fraction / 24.0)),
        "hour_cos": float(np.cos(2.0 * np.pi * hour_fraction / 24.0)),
        "dow_sin": float(np.sin(2.0 * np.pi * day_of_week / 7.0)),
        "dow_cos": float(np.cos(2.0 * np.pi * day_of_week / 7.0)),
        "month_sin": float(np.sin(2.0 * np.pi * (month - 1) / 12.0)),
        "month_cos": float(np.cos(2.0 * np.pi * (month - 1) / 12.0)),
    }

    for col in WEATHER_COLUMNS:
        row[col] = float(weather_values[col])

    n_hist = len(history_values)
    for lag in LAG_STEPS:
        if n_hist < lag:
            raise ValueError(f"Need at least {lag} historical points to compute lag_{lag}, got {n_hist}.")
        row[f"lag_{lag}"] = float(history_values[-lag])

    for window in ROLLING_WINDOWS:
        if n_hist < window:
            raise ValueError(
                f"Need at least {window} historical points to compute rolling_{window}, got {n_hist}."
            )
        window_slice = np.asarray(history_values[-window:], dtype=float)
        row[f"rolling_mean_{window}"] = float(np.mean(window_slice))
        row[f"rolling_std_{window}"] = float(np.std(window_slice, ddof=1)) if window > 1 else 0.0

    return pd.DataFrame([{col: row[col] for col in feature_cols}])
