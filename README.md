# AirSense: PM2.5 / PM10 Forecasting Dashboard

A Streamlit dashboard for exploring the precomputed evaluation, forecast, explainability, and data-quality outputs of **AirSense**—an hourly PM2.5 and PM10 forecasting project for air-quality monitoring stations in **Kolkata and Howrah**.

## Problem

Forecasting short-term hourly particulate matter concentrations (**PM2.5** and **PM10**) at **6h** and **12h** horizons across three monitoring stations:

| Candidate | Station     | Pollutant | Horizon |
|-----------|-------------|-----------|---------|
| `C01`     | Padmapukur  | PM10      | 6h      |
| `C02`     | Victoria    | PM2.5     | 6h      |
| `C03`     | Victoria    | PM10      | 12h     |
| `C04`     | Victoria    | PM2.5     | 12h     |
| `C05`     | Bidhannagar | PM2.5     | 6h      |
| `C06`     | Bidhannagar | PM2.5     | 12h     |

## Data

- Station data comes from the XKDR/CPCB pathway, covering 11 stations in Kolkata and Howrah across nine non-contiguous source periods (not a continuous year).
- Models were trained on data up to `2025-06-24 08:00` using the previous 24 hours of PM2.5 and PM10 only, with no weather inputs.

## Method

- Models were evaluated using saved checkpoints and training-period scalers without retraining or tuning on the test period (`target_time` after `2025-07-29 03:00`).
- The final test was a one-time evaluation declared after the original protocol, which ended at validation. Models were not retrained or tuned using it.
- Each candidate is compared against two simple baselines: **Persistence** (repeating the last observed value) and **Seasonal Naive** (the same hour on the previous day).
- Success is defined as achieving a lower Mean Absolute Error (MAE) than **both** persistence and seasonal naive baselines, with all observations retained.
- Feature reliance is summarized using SHAP values (`results/shap_summary.csv` and `results/shap_by_hour.png`), which reflect **model reliance** rather than physical causality.
- This dashboard (`app.py`) reads **only** the precomputed files in `results/` and does not run or modify any `airsense_*.py` scripts.

## Honest Results

On the final test set, the model beat both baselines in **2 of 6** candidates:

- **Passed (2/6):**
  - `C05` (Bidhannagar PM2.5, 6h): Model MAE `3.64` vs Persistence `3.75` (`+2.91%` gain)
  - `C06` (Bidhannagar PM2.5, 12h): Model MAE `4.35` vs Persistence `4.73` (`+8.15%` gain)
- **Failed (4/6):**
  - `C01` (Padmapukur PM10, 6h): Model MAE `7.35` vs Persistence `6.52` (`-12.70%`)
  - `C02` (Victoria PM2.5, 6h): Model MAE `4.13` vs Persistence `3.82` (`-8.04%`)
  - `C03` (Victoria PM10, 12h): Model MAE `7.34` vs Persistence `6.57` (`-11.65%`)
  - `C04` (Victoria PM2.5, 12h): Model MAE `4.98` vs Persistence `4.56` (`-9.25%`)

Although all 6 candidates showed positive gains on the validation split (`results/baseline_comparison.csv`, `subset = all`), 4 of 6 failed to generalize past the persistence baseline on the final test windows.

## Status and limits

- **Research prototype:** No live data; not for health or policy decisions; no final production model selected.
- **Limited scope:** Only six candidates at three stations were tested, with no weather inputs.
- **Statistical limits:** Test windows overlap and no significance test was done; candidates were shortlisted using validation results.
- **Data review:** The post-cutoff data was not separately quality-reviewed.
- **Explainability:** SHAP was computed on validation data and shows model reliance, not causes.

## How to Run

> **Note:** `results/` is not included in this repository, so the dashboard needs those files to run. The `airsense_*.py` scripts were run in Google Colab with Google Drive paths and are not needed to run the dashboard.

1. Open a terminal in the project folder (`d:\AirSense\airsense_project`).
2. (Recommended) Create and activate a virtual environment:
   PowerShell:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   Command Prompt (`cmd.exe`):
   ```cmd
   python -m venv .venv
   .venv\Scripts\activate.bat
   ```
3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
4. Launch the Streamlit dashboard:
   ```powershell
   streamlit run app.py
   ```
5. Open the local URL shown in the terminal (usually `http://localhost:8501`).
