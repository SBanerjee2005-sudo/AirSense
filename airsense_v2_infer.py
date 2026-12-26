"""Inference for the v2 models: forecast from past data only.
Replay mode: give any origin time; only observations up to that time are used.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

import airsense_v2_final as f
import airsense_v2_model as m2

HOUR = pd.Timedelta(hours=1)
HISTORY_HOURS = 400  # enough for the longest lookback (7 days of seasonal references)
STALE_AFTER_HOURS = 6


def load_wide(root, until=None):
    master = f.read_master(root, pd.Timestamp(until) if until else pd.Timestamp("2100-01-01"))
    return f.wide_tables(master, master["timestamp"].max())


def load_models(model_dir):
    model_dir = Path(model_dir)
    manifest = json.loads((model_dir / "manifest.json").read_text())
    models = {}
    for key, info in manifest["models"].items():
        model = xgb.XGBRegressor()
        model.load_model(str(model_dir / info["file"]))
        models[key] = model
    return models, manifest


def origin_features(wide, station, code, pollutant, horizon, origin, cols):
    """Feature row for one forecast origin. Observations after `origin` are removed first."""
    origin = pd.Timestamp(origin)
    start = origin - HISTORY_HOURS * HOUR
    past = {var: df.loc[start:origin] for var, df in wide.items()}
    assert past["PM2.5"].index[-1] == origin, "Origin is not an hour in the data grid"
    feats, _, _, _, series = m2.base_features(past, station, pollutant, horizon)
    row = feats.iloc[[-1]].copy()
    target_time = origin + horizon * HOUR
    row["target_hour_sin"] = np.sin(2 * np.pi * target_time.hour / 24)
    row["target_hour_cos"] = np.cos(2 * np.pi * target_time.hour / 24)
    row["target_dow"] = target_time.dayofweek
    row["target_doy_sin"] = np.sin(2 * np.pi * target_time.dayofyear / 365.25)
    row["target_doy_cos"] = np.cos(2 * np.pi * target_time.dayofyear / 365.25)
    row["station"] = code
    persistence = series.iloc[-1]
    seasonal = series.shift(24 - horizon).iloc[-1]
    return row[cols], persistence, seasonal


def freshness(wide, now):
    """Hours since the last particle reading at each station, as of `now`."""
    now = pd.Timestamp(now)
    rows = []
    for station in wide["PM2.5"].columns:
        seen = wide["PM2.5"][station].loc[:now].dropna()
        age = (now - seen.index[-1]) / HOUR if len(seen) else np.inf
        rows.append({"station_id": station, "hours_since_last_pm25": age, "stale": age > STALE_AFTER_HOURS})
    return pd.DataFrame(rows)


def forecast(wide, models, manifest, origin, stations=None):
    origin = pd.Timestamp(origin)
    all_stations = manifest["stations"]
    assert list(wide["PM2.5"].columns) == all_stations, "Station order differs from training"
    rows = []
    for code, station in enumerate(all_stations):
        if stations and station not in stations:
            continue
        for pollutant in m2.POLLUTANTS:
            for horizon in m2.HORIZONS:
                key = f"{pollutant}_{horizon}h"
                cols = manifest["models"][key]["features"]
                x, persistence, seasonal = origin_features(wide, station, code, pollutant, horizon, origin, cols)
                if np.isnan(persistence):
                    continue  # no particle reading at the origin hour
                delta = float(models[key].predict(x)[0])
                rows.append({"station_id": station, "pollutant": pollutant, "horizon_h": horizon,
                             "origin": origin, "target_time": origin + horizon * HOUR,
                             "forecast": max(persistence + delta, 0.0),
                             "persistence": persistence, "seasonal_naive": seasonal})
    return pd.DataFrame(rows)
