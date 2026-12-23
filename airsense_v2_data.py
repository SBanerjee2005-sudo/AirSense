"""Step 15: build the v2 hourly master table and freeze the v2 protocol.
Usage in Colab:  import airsense_v2_data as d2; d2.main()
Quality summaries cover the training and validation periods only; the final-test
period is merged into the table but never summarised or inspected here.
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/content/drive/MyDrive/AirSense")
VARIABLES = ["PM2.5", "PM10", "AT", "RH", "WS", "WD", "RF", "BP", "SR", "NO2", "CO", "SO2", "Ozone"]
LIMITS = {"PM2.5": (0, None), "PM10": (0, None), "RH": (0, 100), "WD": (0, 360),
          "WS": (0, None), "RF": (0, None), "SR": (0, None)}
VALIDATION_END = pd.Timestamp("2026-03-31 23:00")

PROTOCOL = {
    "name": "AIRSENSE_FORECAST_V2",
    "splits": {"train": ["2024-10-01 00:00", "2025-09-30 23:00"],
               "validation": ["2025-10-01 00:00", "2026-03-31 23:00"],
               "final_test": ["2026-04-01 00:00", "2026-11-08 23:00"],
               "final_test_status": "locked until models and selection rules are frozen"},
    "targets": "every station and pollutant (PM2.5, PM10) at 6, 12 and 24 hour horizons",
    "forecast_origin_rule": "PM at the origin hour and at the target hour must be present; other inputs may be missing",
    "inputs": "past values only: 24-hour history of PM and weather at the station, gases (NO2, CO, SO2, Ozone), "
              "wind direction as sin/cos, network-mean PM of other stations at the origin hour, and calendar "
              "features of the target time. No weather from the forecast period is used.",
    "baselines": ["persistence (last observed value)", "seasonal naive (same hour on the previous day)"],
    "model": "XGBoost predicting the change from the last observed value; hyperparameters chosen only on "
             "validation from a grid fixed before tuning; final model refit on train plus validation.",
    "metrics": "MAE primary; RMSE and bias secondary; skill = 1 - MAE_model / MAE_best_baseline",
    "success_rule": "skill above zero with a 95% paired block-bootstrap interval (24-hour blocks) excluding zero",
    "reporting": "all station, pollutant and horizon results are reported, including failures; "
                 "multiple comparisons are acknowledged",
    "deviation_from_v1": "v1 test months (2025-07-29 to 2025-09-01) are now training data; v1 results are unchanged",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_raw(raw_dir):
    files = sorted(Path(raw_dir).glob("measurements_*.csv"))
    assert files, f"No raw files in {raw_dir}"
    df = pd.concat((pd.read_csv(f, usecols=["station_id", "parameter_name", "collected_at", "value"])
                    for f in files), ignore_index=True)
    df["collected_at"] = pd.to_datetime(df["collected_at"])
    assert not df.duplicated(["station_id", "parameter_name", "collected_at"]).any(), "duplicate keys"
    assert ((df["collected_at"].dt.minute == 0) & (df["collected_at"].dt.second == 0)).all(), "non-hourly rows"
    return df


def to_wide(df):
    wide = df.pivot(index=["station_id", "collected_at"], columns="parameter_name", values="value")
    wide = wide.reindex(columns=VARIABLES).reset_index().rename(columns={"collected_at": "timestamp"})
    return wide.sort_values(["station_id", "timestamp"]).reset_index(drop=True)


def longest_repeat(series):
    s = series.dropna()
    return int(s.groupby((s != s.shift()).cumsum()).size().max()) if len(s) else 0


def quality_summary(wide):
    part = wide[wide["timestamp"] <= VALIDATION_END]
    rows = []
    for station, g in part.groupby("station_id"):
        hours = int((g["timestamp"].max() - g["timestamp"].min()) / pd.Timedelta(hours=1)) + 1
        for var in VARIABLES:
            s = g[var]
            lo, hi = LIMITS.get(var, (None, None))
            bad = ((s < lo) if lo is not None else False) | ((s > hi) if hi is not None else False)
            rows.append({"station_id": station, "variable": var,
                         "available_%": round(100 * s.notna().sum() / hours, 1),
                         "min": s.min(), "max": s.max(),
                         "outside_physical_range": int(bad.sum()) if hasattr(bad, "sum") else 0,
                         "longest_repeat_hours": longest_repeat(s)})
    return pd.DataFrame(rows)


def main(root=ROOT):
    out = Path(root) / "data/processed_v2"
    out.mkdir(parents=True, exist_ok=True)
    wide = to_wide(load_raw(Path(root) / "data/raw_v2"))
    master = out / "airsense_v2_master_hourly.csv"
    assert not master.exists(), "Master already exists; refusing to overwrite"
    wide.to_csv(master, index=False)

    qc = quality_summary(wide)
    qc.to_csv(out / "v2_quality_summary_train_validation.csv", index=False)

    protocol = dict(PROTOCOL, frozen_at=datetime.now().isoformat(), master_sha256=sha256(master))
    protocol["protocol_sha256"] = hashlib.sha256(
        json.dumps(PROTOCOL, sort_keys=True).encode()).hexdigest()
    (out / "protocol_v2.json").write_text(json.dumps(protocol, indent=2))

    print(f"Master: {len(wide)} rows, {wide['station_id'].nunique()} stations, "
          f"{wide['timestamp'].min()} to {wide['timestamp'].max()}")
    pivot = qc.pivot(index="station_id", columns="variable", values="available_%")[VARIABLES]
    print("\nAvailability (%), training and validation only:\n", pivot.to_string())
    flags = qc[qc["outside_physical_range"] > 0]
    print("\nValues outside physical range (flagged, not removed):",
          "none" if flags.empty else "\n" + flags.to_string(index=False))
    print("\nSaved to", out)


if __name__ == "__main__":
    raise SystemExit("Run from a notebook: import airsense_v2_data as d2; d2.main()")
