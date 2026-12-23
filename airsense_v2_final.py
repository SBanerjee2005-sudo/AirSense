"""Step 17: one-time final test of the v2 models on 2026-04-01 to 2026-11-08.

  pre-flight (validation data only):   m2f.preflight()
  final test (opens the test months):  m2f.final()     <- allowed once
Needs airsense_v2_model.py in the same folder.
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

import airsense_v2_model as m2

ROOT = Path("/content/drive/MyDrive/AirSense")
OUT = ROOT / "reports" / "v2_final_evaluation"
TEST_END = pd.Timestamp("2026-11-08 23:00")
RULES = [
    "Feature set: full (PM, seasonal reference, weather and gas inputs, past values only).",
    "Hyperparameters and tree counts: taken unchanged from the v2.1 validation run.",
    "Final models are refit on train plus validation (targets up to 2026-03-31 23:00).",
    "Test rows: every forecast target after 2026-03-31 23:00 and up to 2026-11-08 23:00.",
    "Success: skill above zero and a 95% day-block bootstrap interval excluding zero.",
    "All 66 station, pollutant and horizon results are reported, including failures.",
    "No retraining, tuning or feature changes after the test is opened.",
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def latest_validation_folder(root):
    folders = sorted((Path(root) / "reports").glob("v2_1_validation_*"))
    assert folders, "No v2_1_validation folder found"
    return folders[-1]


def fit_fixed(train, cols, params, trees):
    """Same settings as the validation run, but a fixed number of trees and no early stopping."""
    model = xgb.XGBRegressor(
        objective="reg:absoluteerror", tree_method="hist", n_estimators=trees + 1,
        learning_rate=0.05, subsample=0.85, colsample_bytree=0.8, reg_lambda=5,
        random_state=42, max_depth=params["max_depth"], min_child_weight=params["min_child_weight"])
    model.fit(train[cols], train["actual"] - train["persistence"], verbose=False)
    return model


def wide_tables(master, end):
    df = master[master["timestamp"] <= end]
    grid = pd.date_range(df["timestamp"].min(), end, freq="h")
    return {v: df.pivot(index="timestamp", columns="station_id", values=v).reindex(grid)
            for v in [c for c in df.columns if c not in ("station_id", "timestamp")]}


def read_master(root, until):
    df = pd.read_csv(Path(root) / "data/processed_v2/airsense_v2_master_hourly.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df[df["timestamp"] <= until]


def build(wide, pollutant, horizon):
    stations = list(wide["PM2.5"].columns)
    frames = [m2.dataset(wide, s, i, pollutant, horizon, "full") for i, s in enumerate(stations)]
    return pd.concat([f[0] for f in frames]), frames[0][1]


def preflight(root=ROOT, val_folder=None):
    root = Path(root)
    val_folder = Path(val_folder) if val_folder else latest_validation_folder(root)
    chosen = json.loads((val_folder / "chosen_hyperparameters.json").read_text())
    saved = pd.read_csv(val_folder / "validation_predictions_full.csv", parse_dates=["target_time"])
    wide = wide_tables(read_master(root, m2.VALID_END), m2.VALID_END)  # no test months loaded
    worst = 0.0
    for pollutant in m2.POLLUTANTS:
        for horizon in m2.HORIZONS:
            data, cols = build(wide, pollutant, horizon)
            train = data[data["target_time"] <= m2.TRAIN_END]
            valid = data[(data["target_time"] > m2.TRAIN_END) & (data["target_time"] <= m2.VALID_END)]
            p = chosen[f"{pollutant}_{horizon}h_full"]
            model = fit_fixed(train, cols, p, p["trees"])
            mine = (valid["persistence"] + model.predict(valid[cols])).clip(lower=0)
            mine = valid[["station_id", "target_time"]].assign(mine=mine.to_numpy())
            old = saved[(saved["pollutant"] == pollutant) & (saved["horizon_h"] == horizon)]
            both = old.merge(mine, on=["station_id", "target_time"])
            assert len(both) == len(old) == len(mine), f"{pollutant} {horizon}h: rows differ"
            gap = float((both["mine"] - both["pred"]).abs().max())
            worst = max(worst, gap)
            assert gap < 0.05, f"{pollutant} {horizon}h: predictions differ by {gap:.3f}"
            print(f"{pollutant} {horizon:2}h: reproduced {len(both)} validation forecasts (max gap {gap:.4f})")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rules.json").write_text(json.dumps(
        {"frozen_at": datetime.now().isoformat(), "rules": RULES, "validation_folder": str(val_folder),
         "hyperparameters": chosen, "script_sha256": sha256(__file__),
         "model_script_sha256": sha256(Path(m2.__file__))}, indent=2))
    print(f"\nPre-flight passed (largest gap {worst:.4f}). Test months were not loaded. Rules saved to {OUT}")


def final(root=ROOT):
    root = Path(root)
    rules = json.loads((OUT / "rules.json").read_text())
    assert rules["script_sha256"] == sha256(__file__), "Script changed after the rules were frozen"
    assert rules["model_script_sha256"] == sha256(Path(m2.__file__)), "Model script changed"
    assert not (OUT / "opened.txt").exists(), "Test data was already opened. Do not run again."
    (OUT / "opened.txt").write_text(datetime.now().isoformat())

    chosen = rules["hyperparameters"]
    wide = wide_tables(read_master(root, TEST_END), TEST_END)
    rows, predictions = [], []
    for pollutant in m2.POLLUTANTS:
        for horizon in m2.HORIZONS:
            data, cols = build(wide, pollutant, horizon)
            fit_part = data[data["target_time"] <= m2.VALID_END]
            test = data[(data["target_time"] > m2.VALID_END) & (data["target_time"] <= TEST_END)]
            p = chosen[f"{pollutant}_{horizon}h_full"]
            model = fit_fixed(fit_part, cols, p, p["trees"])
            pred = (test["persistence"] + model.predict(test[cols])).clip(lower=0)
            label = {"pollutant": pollutant, "horizon_h": horizon, "feature_set": "full"}
            rows += m2.evaluate(test, pred, label)
            predictions.append(test.assign(pred=pred, pollutant=pollutant, horizon_h=horizon)[
                ["station_id", "pollutant", "horizon_h", "target_time", "actual", "pred", "persistence", "seasonal"]])
            print(f"{pollutant} {horizon:2}h done ({len(test)} test rows)")
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "final_test_by_target.csv", index=False)
    pd.concat(predictions).to_csv(OUT / "final_test_predictions.csv", index=False)
    summary = table.groupby(["pollutant", "horizon_h"]).agg(
        targets=("station_id", "size"), beat_baseline=("skill_%", lambda x: int((x > 0).sum())),
        significant=("significant_gain", "sum"), mean_skill_pct=("skill_%", "mean")).round(2)
    summary.to_csv(OUT / "final_test_summary.csv")
    print("\nFinal test summary:\n", summary.to_string())
    print(f"\nOverall: {int((table['skill_%'] > 0).sum())} of {len(table)} beat the better baseline, "
          f"{int(table['significant_gain'].sum())} significantly; mean skill {table['skill_%'].mean():.2f}%")
    print("Saved to", OUT)


if __name__ == "__main__":
    raise SystemExit("Run from a notebook: import airsense_v2_final as m2f; m2f.preflight()")
