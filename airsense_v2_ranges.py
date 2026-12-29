"""80% ranges at forecast time, using the saved quantile models and past data only."""
import json
from pathlib import Path

import pandas as pd
import xgboost as xgb

import airsense_v2_infer as infer
import airsense_v2_intervals as iv


def load_ranges(folder):
    """(models, settings), or None if the range models are not there."""
    folder = Path(folder)
    if not (folder / "settings.json").exists():
        return None
    settings = json.loads((folder / "settings.json").read_text())["models"]
    models = {}
    for key in settings:
        pair = []
        for side in ("low", "high"):
            model = xgb.XGBRegressor()
            model.load_model(str(folder / f"{key}_{side}.json"))
            pair.append(model)
        models[key] = pair
    return models, settings


def add_ranges(wide, ranges, forecasts):
    """Return the forecasts with `low` and `high` columns."""
    models, settings = ranges
    stations = list(wide["PM2.5"].columns)
    lows, highs = [], []
    for r in forecasts.itertuples():
        key = f"{r.pollutant}_{r.horizon_h}h"
        cols = settings[key]["features"]
        row, persistence, _ = infer.origin_features(
            wide, r.station_id, stations.index(r.station_id), r.pollutant, r.horizon_h, r.origin, cols)
        low, high = iv.raw_range(*models[key], row.assign(persistence=persistence), cols)
        low, high = iv.apply_margin(low, high, settings[key]["margin"])
        lows.append(float(low[0]))
        highs.append(float(high[0]))
    return forecasts.assign(low=lows, high=highs)
