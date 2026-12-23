# AirSense: PM2.5 / PM10 Forecasting Dashboard

A Streamlit dashboard for exploring the precomputed evaluation, forecast, explainability, and data-quality outputs of **AirSense**—an hourly PM2.5 and PM10 forecasting project across **11 monitoring stations in Kolkata and Howrah**.

**Version 2 (`results_v2/`)** is the main result in this dashboard. **Version 1 (`results/`)** is preserved as the earlier negative result.

## Version 2 (Main Result)

### Data and Protocol

- **Data:** Station observations came from the XKDR/CPCB data pathway; `results_v2/selected_stations_latest.csv` is the station list covering **11 stations** in Kolkata and Howrah (Belur Math, Botanical Garden, Dasnagar, Padmapukur, Ballygunge, Bidhannagar, Fort William, Jadavpur, Rabindra Bharati University, Rabindra Sarobar, Victoria).
- **Frozen protocol (`results_v2/protocol_v2.json`):**
  - **Train:** `2024-10-01 00:00` to `2025-09-30 23:00`
  - **Validation:** `2025-10-01 00:00` to `2026-03-31 23:00`
  - **Final Test (opened once):** `2026-04-01 00:00` to `2026-11-08 23:00`
- **Targets:** All 11 stations × 2 pollutants (`PM2.5`, `PM10`) × 3 horizons (`6h`, `12h`, `24h`) = **66 targets**.
- **Model & Inputs:** XGBoost predicting the change from the last observed value using past values only (24-hour history of PM and weather at the station, gases NO2/CO/SO2/Ozone, wind direction sin/cos, network-mean PM of other stations at the origin hour, and calendar features of the target time; no future weather). After the first validation run, seasonal-reference features (values at the target hour on earlier days) were added; this was chosen on validation data, before the test was opened. Hyperparameters were chosen on validation (`results_v2/rules.json`), and final models were refit on train plus validation. No retraining, tuning, or feature changes were done after the final test was opened.
- **Baselines & Success Rule:** Compared against **Persistence** (last observed value) and **Seasonal Naive** (same hour on the previous day). Skill is `1 - MAE_model / MAE_best_baseline`, with success requiring skill > 0 and a 95% day-block bootstrap confidence interval excluding zero.

### Honest Results (v2)

On the final test set (`results_v2/final_test_summary.csv` and `results_v2/final_test_by_target.csv`):

- **66 of 66 targets** beat the better baseline (`skill_% > 0`).
- **64 of 66 targets** achieved a statistically significant gain (95% day-block bootstrap CI excluding zero). The 2 non-significant targets are both at **Rabindra Sarobar (`site_5126`) at the 24h horizon** (`PM2.5` 24h: `1.37%`, `PM10` 24h: `1.25%`).
- **Mean skill by pollutant and horizon (`results_v2/final_test_summary.csv`):**
  - `PM2.5 6h`: `16.93%` (`11/11` significant) | `PM10 6h`: `16.52%` (`11/11` significant)
  - `PM2.5 12h`: `13.20%` (`11/11` significant) | `PM10 12h`: `14.76%` (`11/11` significant)
  - `PM2.5 24h`: `5.90%` (`10/11` significant) | `PM10 24h`: `5.83%` (`10/11` significant)

### Limits (v2)

- **Correlated stations & multiple comparisons:** The 11 stations in Kolkata and Howrah are geographically close and experience correlated episodes; the 66 target tests are not adjusted for multiple comparisons.
- **July is weakest:** In `results_v2/monthly_skill_matrix.csv`, `2026-07` has the lowest skill across all 6 pollutant/horizon pairs (`1.8%` to `6.9%`).
- **November is short and underpredicted:** `2026-11` contains only 8 days (ending `2026-11-08 23:00`) and shows systematic negative bias (`-5.38` to `-12.50` in `results_v2/monthly_by_pollutant_horizon.csv`) when concentrations are highest (cause not tested).
- **Validation-only SHAP:** SHAP summaries (`results_v2/shap_v2_group_shares.csv`) were computed on validation data using models refit on the training period only, not the final train+validation fit, and reflect model reliance rather than physical causes.
- **Data quality flags:** `results_v2/v2_quality_summary_train_validation.csv` records repeated-value runs (e.g., rainfall/wind-speed/CO flatlines) and minor out-of-range counts.
- **Research prototype:** Not for live forecasting, health alerts, or policy decisions.

---

## Version 1 (Earlier Negative Result)

Version 1 (`results/`) is preserved under **Page 8: Version 1 (earlier result)** in the dashboard.

- **Data & Protocol:** Models trained on non-contiguous periods up to `2025-06-24 08:00` using the previous 24 hours of PM2.5 and PM10 only (no weather inputs), evaluated on `2025-07-29 04:00` to `2025-09-01 23:00` across 6 candidates (`C01`–`C06`).
- **Honest Result (2 of 6 passed):**
  - **Passed:** `C05` (Bidhannagar PM2.5 6h, `+2.91%`) and `C06` (Bidhannagar PM2.5 12h, `+8.15%`).
  - **Failed:** `C01` (`-12.70%`), `C02` (`-8.04%`), `C03` (`-11.65%`), and `C04` (`-9.25%`).

---

## How to Run

> **Note:** The underlying station data comes from CPCB via XKDR; redistribution terms have not been verified, so data and result files are not included in this repository. `results_v2/` and `results/` are excluded from git via `.gitignore`, so the dashboard requires those folders locally to run. The `airsense_*.py` scripts were run in Google Colab with Google Drive paths and are not needed to run the dashboard.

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
