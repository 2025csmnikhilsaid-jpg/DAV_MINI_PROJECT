"""Dataset discovery, inspection, cleaning, and anomaly detection for PowerLens."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CLEANED_DATA_PATH,
    DAILY_DATA_PATH,
    DATA_PROCESSED_DIR,
    DATA_QUALITY_PATH,
    DATA_RAW_DIR,
    DEFAULT_RAW_FILENAME,
    HOURLY_DATA_PATH,
    RAW_TO_CANONICAL_COLUMNS,
    WEATHER_COLUMNS,
    ZONE_COLUMNS,
)


def find_raw_dataset(raw_dir: Path | str | None = None) -> Path:
    """Locate the raw Tetouan power consumption CSV in data/raw/."""
    search_dir = Path(raw_dir) if raw_dir is not None else DATA_RAW_DIR
    if not search_dir.exists():
        raise FileNotFoundError(
            f"Raw data directory not found: {search_dir}. "
            f"Please create it and place '{DEFAULT_RAW_FILENAME}' inside."
        )

    preferred = search_dir / DEFAULT_RAW_FILENAME
    if preferred.is_file():
        return preferred

    csv_files = sorted(search_dir.glob("*.csv"))
    if csv_files:
        return csv_files[0]

    raise FileNotFoundError(
        f"No CSV dataset found in {search_dir}. "
        f"Please download the UCI Tetouan City power consumption CSV and place it at '{preferred}'."
    )


def load_raw_data(filepath: Path | str | None = None) -> pd.DataFrame:
    """Load raw CSV data from the given path or default raw directory."""
    path = Path(filepath) if filepath is not None else find_raw_dataset()
    if not path.is_file():
        raise FileNotFoundError(f"Raw dataset file does not exist: {path}")
    return pd.read_csv(path)


def _normalize_column_name(col: str) -> str:
    return re.sub(r"\s+", " ", str(col).strip())


def _assign_time_of_day(hour: int) -> str:
    if 0 <= hour < 6:
        return "Night"
    if 6 <= hour < 12:
        return "Morning"
    if 12 <= hour < 18:
        return "Afternoon"
    return "Evening"


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Return structural and quality diagnostics for a raw or cleaned DataFrame."""
    normalized_cols = [_normalize_column_name(c) for c in df.columns]
    missing_per_col = {col: int(df[col].isna().sum()) for col in df.columns}
    duplicate_rows = int(df.duplicated().sum())

    dt_col = None
    for candidate in ("DateTime", "datetime"):
        if candidate in df.columns:
            dt_col = candidate
            break

    date_info: dict[str, Any] = {}
    if dt_col is not None:
        parsed_dt = pd.to_datetime(df[dt_col], errors="coerce")
        valid_dt = parsed_dt.dropna()
        date_info = {
            "unparseable_timestamps": int(parsed_dt.isna().sum()),
            "duplicate_timestamps": int(valid_dt.duplicated().sum()),
            "start_timestamp": str(valid_dt.min()) if not valid_dt.empty else None,
            "end_timestamp": str(valid_dt.max()) if not valid_dt.empty else None,
        }

    return {
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "columns": list(df.columns),
        "normalized_columns": normalized_cols,
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": missing_per_col,
        "total_missing": int(sum(missing_per_col.values())),
        "duplicate_rows": duplicate_rows,
        "date_info": date_info,
    }


def clean_and_preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean column names, parse timestamps, deduplicate, impute gaps, and add time features."""
    raw_report = inspect_dataset(df)

    cleaned = df.copy()
    cleaned.columns = [_normalize_column_name(c) for c in cleaned.columns]
    cleaned = cleaned.rename(columns=RAW_TO_CANONICAL_COLUMNS)

    required_cols = ["datetime"] + WEATHER_COLUMNS + ZONE_COLUMNS
    missing_required = [c for c in required_cols if c not in cleaned.columns]
    if missing_required:
        raise ValueError(f"Dataset is missing required columns: {missing_required}")

    cleaned["datetime"] = pd.to_datetime(cleaned["datetime"], format="mixed", errors="coerce")
    dropped_invalid_dt = int(cleaned["datetime"].isna().sum())
    cleaned = cleaned.dropna(subset=["datetime"])

    for col in WEATHER_COLUMNS + ZONE_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned = cleaned.sort_values("datetime").reset_index(drop=True)
    duplicate_timestamps_removed = int(cleaned.duplicated(subset=["datetime"], keep="first").sum())
    cleaned = cleaned.drop_duplicates(subset=["datetime"], keep="first").reset_index(drop=True)

    missing_before_imputation = int(cleaned[WEATHER_COLUMNS + ZONE_COLUMNS].isna().sum().sum())
    if missing_before_imputation > 0:
        cleaned[WEATHER_COLUMNS + ZONE_COLUMNS] = (
            cleaned[WEATHER_COLUMNS + ZONE_COLUMNS]
            .interpolate(method="linear", limit_direction="both")
            .ffill()
            .bfill()
        )
    missing_after_imputation = int(cleaned[WEATHER_COLUMNS + ZONE_COLUMNS].isna().sum().sum())

    # Aggregate total city demand across all three zones
    cleaned["total_consumption"] = cleaned[ZONE_COLUMNS].sum(axis=1)

    # Calendar and temporal segmentation features
    cleaned["year"] = cleaned["datetime"].dt.year
    cleaned["month"] = cleaned["datetime"].dt.month
    cleaned["month_name"] = cleaned["datetime"].dt.strftime("%b")
    cleaned["day"] = cleaned["datetime"].dt.day
    cleaned["hour"] = cleaned["datetime"].dt.hour
    cleaned["minute"] = cleaned["datetime"].dt.minute
    cleaned["day_of_week"] = cleaned["datetime"].dt.day_of_week
    cleaned["day_name"] = cleaned["datetime"].dt.day_name()
    cleaned["is_weekend"] = cleaned["day_of_week"] >= 5
    cleaned["day_type"] = np.where(cleaned["is_weekend"], "Weekend", "Weekday")
    cleaned["time_of_day"] = cleaned["hour"].map(_assign_time_of_day)
    cleaned["date"] = cleaned["datetime"].dt.date.astype(str)

    quality_summary = {
        "raw_rows": raw_report["row_count"],
        "raw_columns": raw_report["column_count"],
        "raw_duplicate_rows": raw_report["duplicate_rows"],
        "raw_total_missing": raw_report["total_missing"],
        "dropped_invalid_timestamps": dropped_invalid_dt,
        "duplicate_timestamps_removed": duplicate_timestamps_removed,
        "missing_before_imputation": missing_before_imputation,
        "missing_after_imputation": missing_after_imputation,
        "cleaned_rows": int(len(cleaned)),
        "start_datetime": str(cleaned["datetime"].min()),
        "end_datetime": str(cleaned["datetime"].max()),
        "sampling_interval_minutes": float(
            cleaned["datetime"].diff().dt.total_seconds().dropna().median() / 60.0
        )
        if len(cleaned) > 1
        else None,
    }
    return cleaned, quality_summary


def add_anomaly_flags(df: pd.DataFrame, iqr_multiplier: float = 1.5, z_thresh: float = 3.0) -> pd.DataFrame:
    """Flag statistical demand anomalies using IQR and rolling Z-score bounds."""
    out = df.copy()
    target_cols = ZONE_COLUMNS + ["total_consumption"]

    for col in target_cols:
        q1 = out[col].quantile(0.25)
        q3 = out[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - iqr_multiplier * iqr
        upper = q3 + iqr_multiplier * iqr
        out[f"{col}_iqr_anomaly"] = (out[col] < lower) | (out[col] > upper)

        rolling_mean = out[col].rolling(window=144, min_periods=24, center=False).mean()
        rolling_std = out[col].rolling(window=144, min_periods=24, center=False).std().replace(0, np.nan)
        z_scores = ((out[col] - rolling_mean) / rolling_std).abs()
        out[f"{col}_z_anomaly"] = z_scores.fillna(0.0) > z_thresh

    return out


def build_aggregated_views(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create hourly and daily aggregated datasets from cleaned 10-minute records."""
    numeric_mean_cols = WEATHER_COLUMNS
    numeric_sum_cols = ZONE_COLUMNS + ["total_consumption"]

    indexed = df.set_index("datetime")

    hourly_weather = indexed[numeric_mean_cols].resample("1h").mean()
    hourly_power_mean = indexed[numeric_sum_cols].resample("1h").mean()
    hourly = pd.concat([hourly_weather, hourly_power_mean], axis=1).dropna().reset_index()
    hourly["hour"] = hourly["datetime"].dt.hour
    hourly["month"] = hourly["datetime"].dt.month
    hourly["month_name"] = hourly["datetime"].dt.strftime("%b")
    hourly["day_of_week"] = hourly["datetime"].dt.day_of_week
    hourly["day_name"] = hourly["datetime"].dt.day_name()
    hourly["is_weekend"] = hourly["day_of_week"] >= 5
    hourly["day_type"] = np.where(hourly["is_weekend"], "Weekend", "Weekday")

    daily_weather = indexed[numeric_mean_cols].resample("1D").mean()
    daily_power_mean = indexed[numeric_sum_cols].resample("1D").mean()
    daily_power_peak = indexed[numeric_sum_cols].resample("1D").max().add_suffix("_peak")
    daily = pd.concat([daily_weather, daily_power_mean, daily_power_peak], axis=1).dropna().reset_index()
    daily["month"] = daily["datetime"].dt.month
    daily["month_name"] = daily["datetime"].dt.strftime("%b")
    daily["day_of_week"] = daily["datetime"].dt.day_of_week
    daily["is_weekend"] = daily["day_of_week"] >= 5
    daily["day_type"] = np.where(daily["is_weekend"], "Weekend", "Weekday")

    return hourly, daily


def save_processed_data(
    cleaned_df: pd.DataFrame,
    quality_summary: dict[str, Any],
    output_dir: Path | str | None = None,
) -> dict[str, Path]:
    """Save cleaned, hourly, daily datasets and quality summary JSON."""
    out_dir = Path(output_dir) if output_dir is not None else DATA_PROCESSED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    cleaned_path = out_dir / CLEANED_DATA_PATH.name
    hourly_path = out_dir / HOURLY_DATA_PATH.name
    daily_path = out_dir / DAILY_DATA_PATH.name
    quality_path = out_dir / DATA_QUALITY_PATH.name

    flagged = add_anomaly_flags(cleaned_df)
    hourly, daily = build_aggregated_views(flagged)

    flagged.to_csv(cleaned_path, index=False)
    hourly.to_csv(hourly_path, index=False)
    daily.to_csv(daily_path, index=False)
    with open(quality_path, "w", encoding="utf-8") as f:
        json.dump(quality_summary, f, indent=2)

    return {
        "cleaned": cleaned_path,
        "hourly": hourly_path,
        "daily": daily_path,
        "quality": quality_path,
    }


def load_cleaned_data(filepath: Path | str | None = None) -> pd.DataFrame:
    """Load the cleaned CSV dataset with parsed datetime column."""
    path = Path(filepath) if filepath is not None else CLEANED_DATA_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {path}. Run the data preprocessing pipeline first."
        )
    df = pd.read_csv(path, parse_dates=["datetime"])
    return df.sort_values("datetime").reset_index(drop=True)
