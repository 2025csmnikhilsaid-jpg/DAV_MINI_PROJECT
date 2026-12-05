"""Statistical analysis and figure generation for PowerLens."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.config import (
    FIGURES_DIR,
    STAT_SUMMARY_PATH,
    WEATHER_COLUMNS,
    WEATHER_LABELS,
    ZONE_COLUMNS,
    ZONE_LABELS,
)


def compute_statistical_summary(df_clean: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive statistics, correlations, hypothesis tests, and anomaly counts."""
    numeric_cols = WEATHER_COLUMNS + ZONE_COLUMNS + ["total_consumption"]
    desc = df_clean[numeric_cols].describe().round(4).to_dict()

    pearson_corr = df_clean[numeric_cols].corr(method="pearson").round(4).to_dict()
    spearman_corr = df_clean[numeric_cols].corr(method="spearman").round(4).to_dict()

    # Zone contribution and peak summary
    zone_totals = {z: float(df_clean[z].sum()) for z in ZONE_COLUMNS}
    grand_total = sum(zone_totals.values())
    zone_summary = {}
    for z in ZONE_COLUMNS:
        peak_idx = df_clean[z].idxmax()
        zone_summary[z] = {
            "label": ZONE_LABELS[z],
            "mean_kw": round(float(df_clean[z].mean()), 2),
            "median_kw": round(float(df_clean[z].median()), 2),
            "std_kw": round(float(df_clean[z].std()), 2),
            "min_kw": round(float(df_clean[z].min()), 2),
            "max_kw": round(float(df_clean[z].max()), 2),
            "peak_timestamp": str(df_clean.loc[peak_idx, "datetime"]),
            "share_pct": round((zone_totals[z] / grand_total) * 100.0, 2) if grand_total > 0 else 0.0,
        }

    # Weekday vs Weekend Welch's t-test and Mann-Whitney U test per zone & total
    weekday_vs_weekend: dict[str, Any] = {}
    weekday_mask = ~df_clean["is_weekend"]
    weekend_mask = df_clean["is_weekend"]
    for col in ZONE_COLUMNS + ["total_consumption"]:
        wd_vals = df_clean.loc[weekday_mask, col].dropna()
        we_vals = df_clean.loc[weekend_mask, col].dropna()
        t_stat, t_pval = stats.ttest_ind(wd_vals, we_vals, equal_var=False)
        u_stat, u_pval = stats.mannwhitneyu(wd_vals, we_vals, alternative="two-sided")
        weekday_vs_weekend[col] = {
            "weekday_mean": round(float(wd_vals.mean()), 2),
            "weekend_mean": round(float(we_vals.mean()), 2),
            "diff_pct": round(float((wd_vals.mean() - we_vals.mean()) / we_vals.mean() * 100.0), 2),
            "welch_t_stat": round(float(t_stat), 4),
            "welch_p_value": float(t_pval),
            "mann_whitney_u": float(u_stat),
            "mann_whitney_p_value": float(u_pval),
        }

    # One-way ANOVA across months for total consumption
    month_groups = [grp["total_consumption"].to_numpy() for _, grp in df_clean.groupby("month")]
    f_stat, f_pval = stats.f_oneway(*month_groups)

    # Anomaly counts if anomaly columns exist
    anomaly_summary: dict[str, Any] = {}
    for col in ZONE_COLUMNS + ["total_consumption"]:
        iqr_col = f"{col}_iqr_anomaly"
        z_col = f"{col}_z_anomaly"
        anomaly_summary[col] = {
            "iqr_anomalies": int(df_clean[iqr_col].sum()) if iqr_col in df_clean.columns else 0,
            "rolling_z_anomalies": int(df_clean[z_col].sum()) if z_col in df_clean.columns else 0,
        }

    return {
        "descriptive_stats": desc,
        "pearson_correlation": pearson_corr,
        "spearman_correlation": spearman_corr,
        "zone_summary": zone_summary,
        "weekday_vs_weekend": weekday_vs_weekend,
        "monthly_anova": {
            "f_statistic": round(float(f_stat), 4),
            "p_value": float(f_pval),
        },
        "anomaly_summary": anomaly_summary,
    }


def _configure_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 160,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
        }
    )


def generate_eda_figures(
    df_clean: pd.DataFrame,
    test_preds: pd.DataFrame | None = None,
    figures_dir: Path | str | None = None,
) -> list[Path]:
    """Generate and save core EDA, weather, anomaly, and forecast figures."""
    _configure_plot_style()
    out_dir = Path(figures_dir) if figures_dir is not None else FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    palette = {"zone_1": "#2563EB", "zone_2": "#0D9488", "zone_3": "#F59E0B"}

    # 1. Daily total and zone-wise consumption trend
    daily = (
        df_clean.set_index("datetime")[ZONE_COLUMNS + ["total_consumption"]]
        .resample("1D")
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(12, 5))
    for z in ZONE_COLUMNS:
        ax.plot(daily["datetime"], daily[z], label=ZONE_LABELS[z], color=palette[z], linewidth=1.6)
    ax.set_title("Daily Average Electricity Demand by Zone (Tetouan City)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Power Consumption (kW)")
    ax.legend(frameon=True)
    fig.tight_layout()
    p1 = out_dir / "01_daily_zone_trends.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # 2. Hourly load profile by zone
    hourly_prof = df_clean.groupby("hour")[ZONE_COLUMNS].mean()
    fig, ax = plt.subplots(figsize=(10, 5))
    for z in ZONE_COLUMNS:
        ax.plot(hourly_prof.index, hourly_prof[z], marker="o", markersize=4, label=ZONE_LABELS[z], color=palette[z])
    ax.set_title("Average Diurnal (Hourly) Electricity Demand Profile")
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("Average Power Consumption (kW)")
    ax.set_xticks(range(0, 24))
    ax.legend(frameon=True)
    fig.tight_layout()
    p2 = out_dir / "02_hourly_load_profile.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    # 3. Monthly average consumption by zone
    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly_prof = (
        df_clean.groupby("month_name")[ZONE_COLUMNS]
        .mean()
        .reindex([m for m in month_order if m in df_clean["month_name"].unique()])
    )
    ax = monthly_prof.rename(columns=ZONE_LABELS).plot(
        kind="bar",
        figsize=(11, 5),
        color=[palette[z] for z in ZONE_COLUMNS],
        width=0.75,
    )
    ax.set_title("Monthly Mean Electricity Demand by Zone")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average Power Consumption (kW)")
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    p3 = out_dir / "03_monthly_zone_comparison.png"
    plt.savefig(p3)
    plt.close()
    saved.append(p3)

    # 4. Weekday vs Weekend hourly profile (total consumption)
    wd_hourly = df_clean.groupby(["day_type", "hour"])["total_consumption"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(10, 5))
    for col, color in [("Weekday", "#1D4ED8"), ("Weekend", "#EA580C")]:
        if col in wd_hourly.columns:
            ax.plot(wd_hourly.index, wd_hourly[col], marker="s", markersize=4, linewidth=2, label=col, color=color)
    ax.set_title("Weekday vs Weekend Total Electricity Demand by Hour")
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("Total Power Consumption (kW)")
    ax.set_xticks(range(0, 24))
    ax.legend(frameon=True)
    fig.tight_layout()
    p4 = out_dir / "04_weekday_vs_weekend.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(p4)

    # 5. Hour x Day-of-Week Heatmap
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    heatmap_df = (
        df_clean.pivot_table(index="day_name", columns="hour", values="total_consumption", aggfunc="mean")
        .reindex(day_order)
    )
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.heatmap(heatmap_df, cmap="YlGnBu", ax=ax, cbar_kws={"label": "Total Demand (kW)"})
    ax.set_title("Electricity Demand Heatmap: Day of Week vs Hour of Day")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Day of Week")
    fig.tight_layout()
    p5 = out_dir / "05_demand_heatmap_hour_day.png"
    fig.savefig(p5)
    plt.close(fig)
    saved.append(p5)

    # 6. Correlation heatmap (weather + zones + total)
    corr_cols = WEATHER_COLUMNS + ZONE_COLUMNS + ["total_consumption"]
    corr_labels = [WEATHER_LABELS.get(c, ZONE_LABELS.get(c, "Total Demand (kW)")) for c in corr_cols]
    corr_mat = df_clean[corr_cols].corr()
    corr_mat.index = corr_labels
    corr_mat.columns = corr_labels
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Pearson Correlation Matrix: Weather Variables & Zone Demand")
    fig.tight_layout()
    p6 = out_dir / "06_correlation_heatmap.png"
    fig.savefig(p6)
    plt.close(fig)
    saved.append(p6)

    # 7. Weather vs Total Demand (Temperature & Humidity)
    sample_df = df_clean.sample(n=min(5000, len(df_clean)), random_state=42)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.scatterplot(
        data=sample_df,
        x="temperature",
        y="total_consumption",
        alpha=0.35,
        s=15,
        color="#2563EB",
        ax=axes[0],
    )
    sns.regplot(
        data=sample_df,
        x="temperature",
        y="total_consumption",
        scatter=False,
        color="#DC2626",
        ax=axes[0],
    )
    axes[0].set_title("Temperature vs Total Electricity Demand")
    axes[0].set_xlabel("Temperature (°C)")
    axes[0].set_ylabel("Total Power Consumption (kW)")

    sns.scatterplot(
        data=sample_df,
        x="humidity",
        y="total_consumption",
        alpha=0.35,
        s=15,
        color="#0D9488",
        ax=axes[1],
    )
    sns.regplot(
        data=sample_df,
        x="humidity",
        y="total_consumption",
        scatter=False,
        color="#DC2626",
        ax=axes[1],
    )
    axes[1].set_title("Humidity vs Total Electricity Demand")
    axes[1].set_xlabel("Humidity (%)")
    axes[1].set_ylabel("Total Power Consumption (kW)")
    fig.tight_layout()
    p7 = out_dir / "07_weather_vs_demand.png"
    fig.savefig(p7)
    plt.close(fig)
    saved.append(p7)

    # 8. Anomaly detection visualization on total consumption
    if "total_consumption_z_anomaly" in df_clean.columns:
        fig, ax = plt.subplots(figsize=(12, 4.5))
        ax.plot(df_clean["datetime"], df_clean["total_consumption"], color="#64748B", linewidth=0.5, label="Total Demand")
        anoms = df_clean[df_clean["total_consumption_z_anomaly"]]
        ax.scatter(anoms["datetime"], anoms["total_consumption"], color="#EF4444", s=14, label="Rolling Z-Score Anomalies", zorder=4)
        ax.set_title("Total Electricity Demand & Rolling Z-Score Anomalies (|Z| > 3.0)")
        ax.set_xlabel("Date")
        ax.set_ylabel("Total Power Consumption (kW)")
        ax.legend(frameon=True)
        fig.tight_layout()
        p8 = out_dir / "08_demand_anomalies.png"
        fig.savefig(p8)
        plt.close(fig)
        saved.append(p8)

    # 9. Forecast actual vs predicted (last 7 days of test set) if provided
    if test_preds is not None and not test_preds.empty:
        tail_preds = test_preds.tail(144 * 7).copy()
        tail_preds["datetime"] = pd.to_datetime(tail_preds["datetime"])
        fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
        for idx, z in enumerate(ZONE_COLUMNS):
            axes[idx].plot(tail_preds["datetime"], tail_preds[f"{z}_actual"], label="Actual", color="#111827", linewidth=1.3)
            axes[idx].plot(tail_preds["datetime"], tail_preds[f"{z}_rf"], label="Random Forest", color=palette[z], linewidth=1.2, linestyle="--")
            axes[idx].set_title(f"{ZONE_LABELS[z]}: Actual vs Random Forest Forecast (Last 7 Test Days)")
            axes[idx].set_ylabel("Power (kW)")
            axes[idx].legend(loc="upper right", frameon=True)
        axes[-1].set_xlabel("Date")
        fig.tight_layout()
        p9 = out_dir / "09_forecast_actual_vs_predicted.png"
        fig.savefig(p9)
        plt.close(fig)
        saved.append(p9)

    return saved


def save_statistical_summary(summary: dict[str, Any], filepath: Path | str | None = None) -> Path:
    """Persist statistical analysis summary to JSON."""
    out_path = Path(filepath) if filepath is not None else STAT_SUMMARY_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return out_path
