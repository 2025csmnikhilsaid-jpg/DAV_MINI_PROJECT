PowerLens — Electricity Demand & Consumption Analytics Using Data Visualization and Predictive Modelling

PowerLens is an end-to-end Data Analytics, Visualization, and Machine Learning platform built on the UCI Power Consumption of Tetouan City dataset. It combines reproducible preprocessing, statistical hypothesis testing, Google Colab-compatible Jupyter notebooks, chronological multi-zone demand forecasting, and a 5-page interactive Streamlit analytics dashboard.

1. Problem Statement

Urban electricity distribution networks experience sharp diurnal, weekly, and seasonal fluctuations across distinct residential, commercial, and industrial sub-zones. Without fine-grained visibility into load profiles, meteorological sensitivity, and short-term demand trajectories, grid operators face higher peak-provisioning costs and reactive balancing risks. PowerLens transforms 10-minute city telemetry into actionable visual insights and calibrated short-term demand forecasts for all three distribution zones of Tetouan City.

2. Objectives
Inspect & Clean Telemetry: Standardize raw UCI CSV headers, validate chronological timestamps, check for missing/duplicate records, and engineer calendar/temporal segments.
Exploratory & Statistical Analysis: Quantify diurnal, weekday/weekend, and monthly consumption patterns, zone contribution shares, weather correlations, and statistical anomalies.
Leak-Free Demand Forecasting: Engineer strictly past-shifted lag and rolling features, split chronologically (80% train / 20% test), benchmark a 24-hour Seasonal Naive baseline and Ridge Regression against Random Forest Regressors for Zones 1, 2, and 3, and support recursive multi-step future forecasting.
Interactive Decision Dashboard: Deliver a 5-page Streamlit application (streamlit run dashboard/app.py) with interactive date/zone filters, Plotly visualizations, automated insights, and CSV export.
3. Dataset Details
Source: UCI Machine Learning Repository — Power Consumption of Tetouan City (ID: 849)
Local Path: data/raw/Tetuan City power consumption.csv
Coverage: 2017-01-01 00:00:00 to 2017-12-30 23:50:00
Volume & Granularity: 52,416 observations at 10-minute intervals across 9 raw columns:
DateTime: Timestamp of observation
Temperature (°C), Humidity (%), Wind Speed (m/s), general diffuse flows (W/m²), diffuse flows (W/m²)
Zone 1 Power Consumption, Zone 2  Power Consumption, Zone 3  Power Consumption (kW)
4. Project Structure
text
├── data/
│   ├── raw/                        # Raw UCI Tetouan CSV dataset
│   └── processed/                  # Cleaned 10-min, hourly, daily CSVs, test predictions & JSON summaries
├── notebooks/                      # 6 Google Colab-compatible Jupyter notebooks
│   ├── 01_dataset_inspection.ipynb
│   ├── 02_data_cleaning_and_preprocessing.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_statistical_analysis.ipynb
│   ├── 05_feature_engineering.ipynb
│   └── 06_electricity_demand_forecasting.ipynb
├── src/                            # Shared modular Python pipeline
│   ├── config.py                   # Centralized paths & canonical column mappings
│   ├── data_processing.py          # Inspection, cleaning, anomaly flags & aggregations
│   ├── features.py                 # Leak-free lag, rolling & cyclical feature engineering
│   ├── modeling.py                 # Chronological training, evaluation & future forecasting
│   ├── analysis.py                 # Statistical tests & Matplotlib/Seaborn figure export
│   └── run_pipeline.py             # End-to-end reproducible pipeline runner
├── dashboard/                      # 5-page Streamlit interactive application
│   ├── app.py                      # Entry point (`streamlit run dashboard/app.py`)
│   ├── pages/
│   │   ├── 1_Overview.py
│   │   ├── 2_Consumption_Analysis.py
│   │   ├── 3_Zone_Comparison.py
│   │   ├── 4_Weather_Analysis.py
│   │   └── 5_Demand_Forecasting.py
│   └── utils/
│       ├── data_loader.py          # Cached loaders, sidebar filters & CSV exports
│       └── styles.py               # KPI cards, insight panels & Plotly theme
├── models/                         # Saved Random Forest .joblib bundles & evaluation_metrics.json
├── reports/figures/                # Generated high-resolution PNG analysis charts
├── tests/                          # Automated unit, integration & Streamlit AppTest suite
├── requirements.txt
├── .gitignore
└── README.md
5. Methodology
Data Preprocessing (src/data_processing.py)
Normalized irregular whitespace in raw headers (Zone 2  Power Consumption → zone_2, Zone 3  Power Consumption → zone_3).
Parsed timestamps chronologically and verified 0 missing values, 0 duplicate rows, and 10.0-minute median sampling interval across all 52,416 rows.
Computed total_consumption (zone_1 + zone_2 + zone_3), calendar attributes (hour, month, day_of_week, is_weekend, time_of_day), hourly/daily resampled datasets, and IQR / rolling Z-score (|Z| > 3.0, 24h window) anomaly flags.
Exploratory & Statistical Analysis (src/analysis.py)
Zone Contributions & Peaks:
Zone 1: 45.41% share — Mean 32,344.97 kW, Peak 52,204.40 kW (2017-08-07 20:20:00)
Zone 2: 29.54% share — Mean 21,042.51 kW, Peak 37,408.86 kW (2017-07-24 19:40:00)
Zone 3: 25.04% share — Mean 17,835.41 kW, Peak 47,598.33 kW (2017-07-24 20:10:00)
Combined Total: Mean 71,222.89 kW, Peak 134,208.15 kW
Weekday vs. Weekend Comparison: Weekdays average 71,999.15 kW vs. 69,282.23 kW on weekends (+3.92% higher on weekdays; Welch's 
𝑡
=
16.38
t=16.38, 
𝑝
=
5.52
×
10
−
60
p=5.52×10
−60
; Mann-Whitney 
𝑝
=
4.34
×
10
−
72
p=4.34×10
−72
).
Monthly Seasonality: One-way ANOVA confirms statistically significant monthly variation in total demand (
𝐹
=
1191.50
F=1191.50, 
𝑝
<
10
−
16
p<10
−16
).
Weather Correlations (with total_consumption):
Temperature: Pearson 
𝑟
=
+
0.4882
r=+0.4882 (Spearman 
𝜌
=
+
0.4687
ρ=+0.4687)
Humidity: Pearson 
𝑟
=
−
0.2991
r=−0.2991 (Spearman 
𝜌
=
−
0.3055
ρ=−0.3055)
Wind Speed: Pearson 
𝑟
=
+
0.2217
r=+0.2217 (Spearman 
𝜌
=
+
0.1068
ρ=+0.1068)
Machine Learning Methodology (src/features.py, src/modeling.py)
Leak-Free Features (29 total):
Cyclical calendar encodings (hour_sin, hour_cos, dow_sin, dow_cos, month_sin, month_cos, is_weekend_int, hour, minute, day_of_week, month)
Meteorological inputs (temperature, humidity, wind_speed, general_diffuse_flows, diffuse_flows)
Lagged demand (lag_1, lag_2, lag_3, lag_6, lag_12, lag_144 [24h], lag_1008 [7d])
Strictly past-shifted rolling statistics (shift(1).rolling(w) mean & std for w in 1h, 6h, 24h)
Chronological Split: First 80% (41,126 rows, 2017-01-08 to 2017-10-20 14:10) for training; final 20% (10,282 rows, 2017-10-20 14:20 to 2017-12-30 23:50) for out-of-sample testing with zero shuffling.
Models Evaluated: Seasonal Naive (24h Lag), Ridge Regression, and Random Forest Regressor (n_estimators=80, max_depth=16, min_samples_leaf=5).
6. Evaluation Results (Chronological Test Set)
Zone	Model	MAE (kW)	RMSE (kW)	R²	MAPE (%)
Zone 1	Seasonal Naive (24h Lag)	1,007.40	1,495.73	0.9409	3.48%
Zone 1	Ridge Regression	235.73	360.94	0.9966	0.81%
Zone 1	Random Forest Regressor	253.74	380.52	0.9962	0.88%
Zone 2	Seasonal Naive (24h Lag)	1,188.53	1,780.85	0.8954	5.39%
Zone 2	Ridge Regression	195.20	314.15	0.9967	0.85%
Zone 2	Random Forest Regressor	200.33	307.30	0.9969	0.88%
Zone 3	Seasonal Naive (24h Lag)	664.49	1,210.22	0.8661	5.53%
Zone 3	Ridge Regression	165.43	267.52	0.9935	1.43%
Zone 3	Random Forest Regressor	218.04	356.88	0.9884	2.01%

Key Finding: Both Ridge Regression and Random Forest reduce RMSE by 70%–83% relative to the 24-hour Seasonal Naive baseline across all three zones. Because 10-minute grid demand exhibits strong short-term autocorrelation (lag_1 accounts for >99% of one-step RF split importance), linear Ridge Regression remains highly competitive on single-step evaluation, especially in Zone 3 during autumn/winter baseline shifts.

7. Dashboard Features

Launch with streamlit run dashboard/app.py to explore five interactive pages:

Overview: KPI cards (Total MWh, Average kW, Peak kW + timestamp, Highest-Consuming Zone), multi-granularity trend explorer, zone contribution donut chart, and automated insights.
Consumption Analysis: Hourly diurnal profiles, monthly bar comparisons, daily mean vs. peak series, weekday vs. weekend profiles, time-of-day period breakdowns, and Hour × Day / Hour × Month heatmaps.
Zone Comparison: Interactive zone selector, average vs. peak demand bars, contribution percentages, distribution boxplots, and summary table.
Weather Analysis: Temperature, humidity, and wind speed vs. demand scatter plots with fitted linear trends, Pearson correlation heatmap, and dynamic weather findings.
Demand Forecasting: Zone selector, test-set actual vs. predicted comparison, interactive 6h–72h recursive future forecast with empirical residual bands, model benchmark table, feature importances, CSV downloads, and forecast limitations.
8. Installation & Execution
1. Install Dependencies
bash
pip install -r requirements.txt
2. Place Raw Dataset

Ensure the UCI dataset CSV is placed at:

text
data/raw/Tetuan City power consumption.csv
3. Run the End-to-End Data & ML Pipeline
bash
python src/run_pipeline.py

This populates data/processed/, models/, and reports/figures/.

4. Launch the Streamlit Dashboard
bash
streamlit run dashboard/app.py

(If streamlit is not on your shell PATH on Windows, run python -m streamlit run dashboard/app.py.)

5. Run the Automated Test Suite
bash
python -m pytest -v
6. Using Notebooks in Google Colab

Upload any notebook from notebooks/ to Google Colab. Each notebook automatically detects Colab and prompts to upload Tetuan City power consumption.csv if not already present in /content/powerlens/data/raw/.

9. Limitations
Single-Year Telemetry: Dataset covers 2017 only; multi-year climate drift, demographic growth, and explicit national holiday calendars are absent.
Recursive Multi-Step Uncertainty: Horizons beyond 10 minutes feed prior predictions back into lag features (lag_1, lag_6, etc.), causing error accumulation over 24–72 hour windows.
Future Weather Proxy: Future horizon forecasts in the dashboard use an hourly median diurnal weather profile from the trailing 14 days rather than live numerical weather predictions.
Single-Step Lag Dominance: At 10-minute resolution, lag_1 dominates tree splits; direct multi-horizon models (e.g., predicting 
𝑡
+
6
t+6 or 
𝑡
+
144
t+144 directly) would behave differently from one-step models.
10. Future Enhancements
Integrate direct multi-horizon forecasting models (e.g., LightGBM/XGBoost or Temporal Fusion models) alongside one-step recursive models.
Connect live weather forecast APIs (Open-Meteo / Meteo) for operational day-ahead predictions.
Add holiday/event calendar encodings for Morocco and anomaly alerting thresholds in the dashboard.
Containerize the pipeline and dashboard with Docker for one-command cloud deployment.
