"""One-time final evaluation of the six frozen candidates.

  python airsense_final.py          pre-flight: validation data only, writes the rules
  python airsense_final.py --final  opens the post-cutoff data, allowed once
"""
import json
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

import airsense_c9 as c9

HOUR = pd.Timedelta(hours=1)
POLLUTANTS = ["PM2.5", "PM10"]  # frozen channel order
CANDIDATES = [("C01", "site_1416", 6, "PM10"), ("C02", "site_309", 6, "PM2.5"),
              ("C03", "site_309", 12, "PM10"), ("C04", "site_309", 12, "PM2.5"),
              ("C05", "site_5129", 6, "PM2.5"), ("C06", "site_5129", 12, "PM2.5")]
RULES = [
    "Amendment to AIRSENSE_FORECAST_EXPANSION_V1, which generated no test windows.",
    "Test windows: every target hour is after 2025-07-29 03:00.",
    "Saved models and training-period scalers only. No retraining or tuning.",
    "C04 and C05 are primary; C01, C02, C03 and C06 are secondary.",
    "Success: MAE lower than both persistence and seasonal naive.",
    "No observations excluded. Every result is reported.",
]


def paired_series(master, station):
    m = master[master["station_id"] == station]
    return m.pivot(index="collected_at", columns="parameter_name",
                   values="value")[POLLUTANTS].dropna().sort_index()


def windows(series, horizon, keep):
    """24 h input, then `horizon` hours of target, never across a gap."""
    times, values = series.index, series.to_numpy()
    X, Y, T = [], [], []
    for i in range(24, len(series) - horizon + 1):
        first, last = times[i], times[i + horizon - 1]
        if last - times[i - 24] == (23 + horizon) * HOUR and keep(first, last):
            X.append(values[i - 24:i])
            Y.append(values[i:i + horizon])
            T.append(times[i:i + horizon])
    return np.array(X), np.array(Y), T


def predict(model, scalers, station, X):
    rows = scalers[scalers["station_id"] == station].set_index("pollutant").loc[POLLUTANTS]
    center = rows["center_value"].to_numpy()
    scale = rows["scale_value"].to_numpy()
    # Same order of operations as sklearn used on float32 data during training.
    # A different rounding can move a value across a tree split.
    scaled = X.astype("float32")
    scaled -= center
    scaled /= scale
    out = model.predict(scaled.reshape(len(X), -1)).reshape(len(X), -1, 2)
    return out * scale + center


def load_models():
    folder = c9.ROOT / "data/processed/model_artifacts_expansion_v1"
    prints = pd.read_csv(c9.VAL / "model_artifact_fingerprints.csv")
    models = {}
    for r in prints.itertuples():
        path = folder / r.model_file
        assert c9.sha256(path) == r.sha256, f"Model file changed: {r.model_file}"
        models[r.station_id, r.horizon_hours] = joblib.load(path)
    return models


def load_master(until=None):
    m = pd.read_csv(c9.ROOT / "data/processed/airsense_master_observations.csv",
                    usecols=["station_id", "parameter_name", "collected_at", "value"])
    m["collected_at"] = pd.to_datetime(m["collected_at"])
    return m if until is None else m[m["collected_at"] <= until]


def preflight(models, scalers, out):
    """Rebuild validation forecasts from the master file; they must match the saved ones."""
    master = load_master(until=c9.CUTOFF)
    saved = c9.load_predictions(c9.VAL)
    train_end = pd.Timestamp("2025-06-24 08:00")
    for cid, station, h, pollutant in CANDIDATES:
        X, Y, T = windows(paired_series(master, station), h,
                          lambda first, last: first > train_end and last <= c9.CUTOFF)
        ch = POLLUTANTS.index(pollutant)
        pred = predict(models[station, h], scalers, station, X)[:, :, ch]
        mine = pd.DataFrame({"target_start": np.repeat([t[0] for t in T], h),
                             "lead_hour": np.tile(np.arange(1, h + 1), len(T)),
                             "mine": pred.ravel()})
        old = saved[saved["candidate_id"] == cid].copy()
        old["target_start"] = pd.to_datetime(old["target_start"])
        both = old.merge(mine, on=["target_start", "lead_hour"])
        assert len(both) == len(old) == len(mine), f"{cid}: windows differ ({len(mine)} vs {len(old)})"
        assert np.allclose(both["mine"], both["predicted_ug_m3"], atol=0.05), f"{cid}: predictions differ"
        print(f"{cid}: reproduced {len(both)} saved validation forecasts")
    out.mkdir(parents=True, exist_ok=True)
    (out / "rules.json").write_text(json.dumps(
        {"frozen_at": datetime.now().isoformat(), "rules": RULES,
         "script_sha256": c9.sha256(c9.Path(__file__))}, indent=2))
    print("\nPre-flight passed. Test data was not used. Rules saved to", out)


def final(models, scalers, out):
    rules = out / "rules.json"
    assert rules.exists(), "Run the pre-flight first"
    frozen = json.loads(rules.read_text())["script_sha256"]
    assert frozen == c9.sha256(c9.Path(__file__)), "Script changed after the rules were frozen"
    assert not (out / "opened.txt").exists(), "Test data was already opened. Do not run again."
    (out / "opened.txt").write_text(datetime.now().isoformat())

    master = load_master()
    rows, forecasts = [], []
    for cid, station, h, pollutant in CANDIDATES:
        X, Y, T = windows(paired_series(master, station), h,
                          lambda first, last: first > c9.CUTOFF)
        if len(X) == 0:
            rows.append({"candidate_id": cid, "windows": 0})
            continue
        ch = POLLUTANTS.index(pollutant)
        actual = Y[:, :, ch]
        preds = {"model": predict(models[station, h], scalers, station, X)[:, :, ch],
                 "persistence": np.repeat(X[:, -1:, ch], h, axis=1),
                 "seasonal": X[:, :h, ch]}
        mae = {k: np.abs(actual - p).mean() for k, p in preds.items()}
        error = preds["model"] - actual
        rows.append({"candidate_id": cid, "windows": len(X), **mae,
                     "RMSE": np.sqrt((error ** 2).mean()),
                     "bias_pred_minus_actual": error.mean(),
                     "gain_vs_best_%": 100 * (1 - mae["model"] / min(mae["persistence"], mae["seasonal"])),
                     "success": mae["model"] < min(mae["persistence"], mae["seasonal"])})
        forecasts.append(pd.DataFrame({
            "candidate_id": cid, "target_time": np.concatenate(T),
            "actual": actual.ravel(), **{k: p.ravel() for k, p in preds.items()}}))
    table = pd.DataFrame(rows)
    table.to_csv(out / "final_test_metrics.csv", index=False)
    pd.concat(forecasts).to_csv(out / "final_test_forecasts.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    out = c9.ROOT / "reports/final_evaluation_v1"
    scalers = pd.read_csv(c9.VAL / "scaler_object_mapping.csv")
    step = final if "--final" in sys.argv else preflight
    step(load_models(), scalers, out)
