"""Centralized paths, column definitions, and constants for PowerLens."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"

DEFAULT_RAW_FILENAME = "Tetuan City power consumption.csv"
CLEANED_DATA_PATH = DATA_PROCESSED_DIR / "tetouan_cleaned.csv"
HOURLY_DATA_PATH = DATA_PROCESSED_DIR / "tetouan_hourly.csv"
DAILY_DATA_PATH = DATA_PROCESSED_DIR / "tetouan_daily.csv"
DATA_QUALITY_PATH = DATA_PROCESSED_DIR / "data_quality_summary.json"
STAT_SUMMARY_PATH = DATA_PROCESSED_DIR / "statistical_summary.json"
TEST_PREDICTIONS_PATH = DATA_PROCESSED_DIR / "forecast_test_predictions.csv"
EVALUATION_METRICS_PATH = MODELS_DIR / "evaluation_metrics.json"

# Mapping from whitespace-normalized raw CSV headers to canonical column names
RAW_TO_CANONICAL_COLUMNS = {
    "DateTime": "datetime",
    "Temperature": "temperature",
    "Humidity": "humidity",
    "Wind Speed": "wind_speed",
    "general diffuse flows": "general_diffuse_flows",
    "diffuse flows": "diffuse_flows",
    "Zone 1 Power Consumption": "zone_1",
    "Zone 2 Power Consumption": "zone_2",
    "Zone 3 Power Consumption": "zone_3",
}

ZONE_COLUMNS = ["zone_1", "zone_2", "zone_3"]

ZONE_LABELS = {
    "zone_1": "Zone 1",
    "zone_2": "Zone 2",
    "zone_3": "Zone 3",
}

WEATHER_COLUMNS = [
    "temperature",
    "humidity",
    "wind_speed",
    "general_diffuse_flows",
    "diffuse_flows",
]

WEATHER_LABELS = {
    "temperature": "Temperature (°C)",
    "humidity": "Humidity (%)",
    "wind_speed": "Wind Speed (m/s)",
    "general_diffuse_flows": "General Diffuse Flows (W/m²)",
    "diffuse_flows": "Diffuse Flows (W/m²)",
}

STEPS_PER_HOUR = 6  # 10-minute sampling interval
STEPS_PER_DAY = 144
STEPS_PER_WEEK = 1008
