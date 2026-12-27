# AirSense: PM2.5 / PM10 Forecasting Dashboard

Hourly PM2.5 and PM10 forecasting for **11 monitoring stations in Kolkata and Howrah**, 6, 12 and 24 hours ahead. The project has an evaluation on past unseen data, a Streamlit dashboard, a FastAPI service and automated tests.

**This is a research prototype. It is not a live or real-time forecaster, and it must not be used for health decisions.**

**Version 2** is the main result. **Version 1** is kept as the earlier negative result.

## What Is in the Prototype

- **Dashboard (`app.py`):** pages 1 to 8 show the precomputed results, and page 9, **Forecast now (replay mode)**, runs the saved models from a chosen past hour.
- **API (`airsense_api.py`):** replay forecasts, observed AQI and alert decisions.
- **Forecast code (`airsense_v2_infer.py`):** builds the features using only readings up to the chosen hour.
- **AQI and alerts (`airsense_v2_aqi.py`, `airsense_v2_alerts.py`):** CPCB-style AQI from observed data, and a demonstration alert rule. No messages are sent to anyone.
- **Tests (`tests/`):** run on GitHub Actions after each push to `main`. They use made-up data, so they check the code and say nothing about forecast accuracy.

## Replay Mode

Replay mode picks a past hour, forecasts using only earlier readings, and shows what was recorded afterwards.

The models used here (`airsense_v2_prod_train.py`) were trained on **all** data up to `2026-11-08`, including the hours you can replay. **A close match in replay mode is not evidence of accuracy.** These production models have no held-out evaluation. The evidence for the method is the Version 2 final test below, which used different model fits.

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
- **Scope:** one city area and about two years of data. Results may not apply elsewhere.
- **Overlapping windows:** forecast windows overlap, so hourly errors are not independent.
- **Validation was used for choices:** features and settings were chosen on validation data.
- **Weather adds little:** on validation, mean skill was `12.60%` with all inputs and `12.02%` with PM only.
- **Sensors:** there is no independent calibration of the station readings.
- **Forecast bands:** they apply 24-hour CPCB breakpoints to hourly forecasts. They are indicative only, not an official AQI or an AQI forecast.
- **AQI assumptions:** an 8-hour window needs at least 6 valid hours, and the Severe band is extrapolated and capped at 500.
- **Data terms:** redistribution terms have not been verified.

## Future Work

- **Live data:** an hourly concentration feed for these stations is needed, with its terms checked, stored history, a scheduled job and a new accuracy check on the live data.

---

## Version 1 (Earlier Negative Result)

Version 1 (`results/`) is preserved under **Page 8: Version 1 (earlier result)** in the dashboard.

- **Data & Protocol:** Models trained on non-contiguous periods up to `2025-06-24 08:00` using the previous 24 hours of PM2.5 and PM10 only (no weather inputs), evaluated on `2025-07-29 04:00` to `2025-09-01 23:00` across 6 candidates (`C01`–`C06`).
- **Honest Result (2 of 6 passed):**
  - **Passed:** `C05` (Bidhannagar PM2.5 6h, `+2.91%`) and `C06` (Bidhannagar PM2.5 12h, `+8.15%`).
  - **Failed:** `C01` (`-12.70%`), `C02` (`-8.04%`), `C03` (`-11.65%`), and `C04` (`-9.25%`).

---

## How to Run

> **Note:** The station data comes from CPCB via XKDR. Redistribution terms have not been verified, so data, models and result files are not in this repository.

**Files you need locally**

- Dashboard pages 1 to 8: the `results_v2/` and `results/` folders.
- Page 9 and the API: `local_data/data/processed_v2/airsense_v2_master_hourly.csv` and `local_data/data/models_v2_prod/` (6 model files and `manifest.json`). Set `AIRSENSE_DATA_ROOT` to use a folder other than `local_data/`.

**Setup** (Python 3.11, Windows Command Prompt)

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

**Dashboard**

```cmd
streamlit run app.py
```

**API** (then open `http://127.0.0.1:8000/docs`)

```cmd
python -m uvicorn airsense_api:app
```

| Endpoint | What it returns |
|---|---|
| `GET /health` | Data range and number of models loaded |
| `GET /stations` | Station ids and names |
| `GET /forecast?origin=2026-11-01T12:00` | Replay forecasts with indicative bands |
| `GET /aqi?station=site_1416&at=2026-11-01T12:00` | AQI from observed readings |
| `POST /alerts?origin=2026-11-01T12:00` | Alert decisions, also written to `local_data/logs/` |

**Tests** (no data files needed)

```cmd
python -m pytest -q
```

The data download, training and evaluation scripts were run in Google Colab with Google Drive paths.
