"""Why did the model make this forecast? Exact tree contributions (TreeSHAP) built into XGBoost.

The models predict the CHANGE from the last reading, so the parts add up to that change:
typical change + contribution of each group = predicted change.
They show what the model relied on, not what causes pollution.
"""
import pandas as pd
import xgboost as xgb

import airsense_v2_infer as infer

GROUPS = {
    "Recent readings at this station": ["now", "lag1", "lag2", "lag3", "lag6", "lag12", "lag24",
                                        "mean24", "std24", "other_pm_now"],
    "Same hour on earlier days": ["seas1", "seas2", "seas_mean7", "seas1_minus_now", "anomaly_vs_yesterday"],
    "Other stations": ["network_now", "network_mean24"],
    "Time of day, season and station": ["target_hour_sin", "target_hour_cos", "target_dow",
                                        "target_doy_sin", "target_doy_cos", "station"],
    "Weather": ["AT", "RH", "WS", "WD_sin", "WD_cos", "RF", "RF6", "RF24", "BP", "BP_d6", "SR"],
    "Gases": ["NO2", "CO", "SO2", "Ozone"],
}
GROUP_OF = {feature: group for group, features in GROUPS.items() for feature in features}


def explain(wide, models, manifest, station, pollutant, horizon, origin):
    """Dict with the last reading, the model's typical change, each group's push and the predicted change."""
    key = f"{pollutant}_{horizon}h"
    cols = manifest["models"][key]["features"]
    unknown = [c for c in cols if c not in GROUP_OF]
    assert not unknown, f"Features without a group: {unknown}"
    code = manifest["stations"].index(station)
    row, last_reading, _ = infer.origin_features(wide, station, code, pollutant, horizon, origin, cols)
    model = models[key]
    booster = model.get_booster()
    best = getattr(booster, "best_iteration", None)  # match model.predict after early stopping
    used = (0, best + 1) if best is not None else (0, 0)  # (0, 0) means every tree
    parts = booster.predict(xgb.DMatrix(row), pred_contribs=True, iteration_range=used)[0]
    pushes = pd.Series(parts[:-1], index=cols).groupby(GROUP_OF).sum()
    return {"last_reading": float(last_reading), "typical_change": float(parts[-1]),
            "pushes": {g: float(pushes[g]) for g in pushes.abs().sort_values(ascending=False).index},
            "change": float(parts.sum())}


def sentence(result, pollutant, horizon):
    change, last = result["change"], result["last_reading"]
    if abs(change) < 0.5:
        move = f"stay close to the last reading of {last:.0f} µg/m³"
    else:
        word = "rise" if change > 0 else "fall"
        move = f"{word} by about {abs(change):.0f} from the last reading of {last:.0f} µg/m³"
    top, value = next(iter(result["pushes"].items()))
    direction = "up" if value > 0 else "down"
    return (f"In {horizon} hours the model expects {pollutant} to {move}. "
            f"The strongest influence is **{top.lower()}**, pushing the forecast {direction}.")
