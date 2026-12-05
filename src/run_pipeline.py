"""End-to-end reproducible PowerLens execution pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running directly as `python src/run_pipeline.py`
if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from src.analysis import compute_statistical_summary, generate_eda_figures, save_statistical_summary
from src.config import TEST_PREDICTIONS_PATH
from src.data_processing import (
    add_anomaly_flags,
    clean_and_preprocess,
    load_raw_data,
    save_processed_data,
)
from src.modeling import train_and_save_all_zones


def run_full_pipeline() -> dict:
    """Execute cleaning, statistical analysis, ML training, and chart generation."""
    print("[1/5] Loading raw dataset from data/raw/...")
    raw_df = load_raw_data()

    print("[2/5] Cleaning, deduplicating, and engineering calendar/anomaly features...")
    cleaned_df, quality_summary = clean_and_preprocess(raw_df)
    flagged_df = add_anomaly_flags(cleaned_df)
    saved_paths = save_processed_data(cleaned_df, quality_summary)
    print(f"      Cleaned rows: {quality_summary['cleaned_rows']} ({quality_summary['start_datetime']} -> {quality_summary['end_datetime']})")

    print("[3/5] Computing statistical summaries...")
    stat_summary = compute_statistical_summary(flagged_df)
    save_statistical_summary(stat_summary)

    print("[4/5] Training chronological forecasting models for Zones 1, 2, and 3...")
    eval_metrics = train_and_save_all_zones(flagged_df)

    print("[5/5] Generating EDA and forecast figures in reports/figures/...")
    import pandas as pd
    test_preds = pd.read_csv(TEST_PREDICTIONS_PATH)
    figures = generate_eda_figures(flagged_df, test_preds=test_preds)

    summary = {
        "quality_summary": quality_summary,
        "saved_data": {k: str(v) for k, v in saved_paths.items()},
        "evaluation_metrics": eval_metrics,
        "figures_count": len(figures),
    }
    print("Pipeline completed successfully.")
    print(json.dumps({z: eval_metrics[z]["metrics"] for z in eval_metrics}, indent=2))
    return summary


if __name__ == "__main__":
    run_full_pipeline()
