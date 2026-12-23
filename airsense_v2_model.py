"""Step 16 (v2.1, with seasonal-reference features): v2 models, trained on the training period and judged on validation only.
Never loads data after 2026-03-31 23:00. Usage in Colab:
    import airsense_v2_model as m2; m2.main()
"""
import json
import itertools
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path("/content/drive/MyDrive/AirSense")
TRAIN_END = pd.Timestamp("2025-09-30 23:00")
VALID_END = pd.Timestamp("2026-03-31 23:00")
HORIZONS = (6, 12, 24)
POLLUTANTS = ("PM2.5", "PM10")
GRID = [{"max_depth": d, "min_child_weight": w} for d, w in itertools.product((3, 5), (5, 20))]
FEATURE_SETS = ("pm_only", "pm_weather", "full")
HOUR = pd.Timedelta(hours=1)
SEED = 20261220


def load_master(path):
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df[df["timestamp"] <= VALID_END].copy()  # the final-test months are dropped here
    assert df["timestamp"].max() <= VALID_END
    return df


def station_wide(df):
    """Dict: variable -> DataFrame (hourly grid x station)."""
    grid = pd.date_range(df["timestamp"].min(), VALID_END, freq="h")
    out = {}
    for var in [c for c in df.columns if c not in ("station_id", "timestamp")]:
        out[var] = df.pivot(index="timestamp", columns="station_id", values=var).reindex(grid)
    return out


def base_features(wide, station, pollutant, horizon):
    s = wide[pollutant][station]
    other = wide["PM10" if pollutant == "PM2.5" else "PM2.5"][station]
    others = wide[pollutant].drop(columns=station)
    net = others.mean(axis=1)
    f = pd.DataFrame(index=s.index)
    f["now"] = s
    for lag in (1, 2, 3, 6, 12, 24):
        f[f"lag{lag}"] = s.shift(lag)
    f["mean24"] = s.rolling(24, min_periods=12).mean()
    f["std24"] = s.rolling(24, min_periods=12).std()
    f["other_pm_now"] = other
    f["network_now"] = net
    f["network_mean24"] = net.rolling(24, min_periods=12).mean()
    # Seasonal reference: the value at the target hour on earlier days (past data only)
    f["seas1"] = s.shift(24 - horizon)
    f["seas2"] = s.shift(48 - horizon)
    f["seas_mean7"] = pd.concat([s.shift(24 * k - horizon) for k in range(1, 8)], axis=1).mean(axis=1)
    f["seas1_minus_now"] = f["seas1"] - s
    f["anomaly_vs_yesterday"] = s - s.shift(24)
    pm_cols = list(f.columns)
    rad = np.deg2rad(wide["WD"][station])
    f["AT"], f["RH"], f["WS"] = wide["AT"][station], wide["RH"][station], wide["WS"][station]
    f["WD_sin"], f["WD_cos"] = np.sin(rad), np.cos(rad)
    f["RF"] = wide["RF"][station]
    f["RF6"], f["RF24"] = f["RF"].rolling(6, min_periods=3).sum(), f["RF"].rolling(24, min_periods=12).sum()
    f["BP"] = wide["BP"][station]
    f["BP_d6"] = f["BP"] - f["BP"].shift(6)
    f["SR"] = wide["SR"][station]
    weather_cols = [c for c in f.columns if c not in pm_cols]
    for gas in ("NO2", "CO", "SO2", "Ozone"):
        f[gas] = wide[gas][station]
    gas_cols = ["NO2", "CO", "SO2", "Ozone"]
    return f, pm_cols, weather_cols, gas_cols, s


def dataset(wide, station, code, pollutant, horizon, feature_set):
    f, pm_cols, weather_cols, gas_cols, s = base_features(wide, station, pollutant, horizon)
    target_time = f.index + horizon * HOUR
    f["target_hour_sin"] = np.sin(2 * np.pi * target_time.hour / 24)
    f["target_hour_cos"] = np.cos(2 * np.pi * target_time.hour / 24)
    f["target_dow"] = target_time.dayofweek
    f["target_doy_sin"] = np.sin(2 * np.pi * target_time.dayofyear / 365.25)
    f["target_doy_cos"] = np.cos(2 * np.pi * target_time.dayofyear / 365.25)
    f["station"] = code
    calendar = ["target_hour_sin", "target_hour_cos", "target_dow", "target_doy_sin", "target_doy_cos", "station"]
    cols = pm_cols + calendar
    if feature_set in ("pm_weather", "full"):
        cols += weather_cols
    if feature_set == "full":
        cols += gas_cols
    out = f[cols].copy()
    out["target_time"] = target_time
    out["actual"] = s.shift(-horizon)
    out["persistence"] = s
    out["seasonal"] = s.shift(24 - horizon)
    out["station_id"] = station
    return out[out["actual"].notna() & out["persistence"].notna()], cols


def fit(train, valid, cols, params):
    model = xgb.XGBRegressor(
        objective="reg:absoluteerror", eval_metric="mae", tree_method="hist", n_estimators=600,
        learning_rate=0.05, subsample=0.85, colsample_bytree=0.8, reg_lambda=5,
        early_stopping_rounds=40, random_state=42, **params)
    model.fit(train[cols], train["actual"] - train["persistence"],
              eval_set=[(valid[cols], valid["actual"] - valid["persistence"])], verbose=False)
    pred = valid["persistence"] + model.predict(valid[cols])
    return model, pred.clip(lower=0)


def block_bootstrap(diff, days, draws=2000):
    """95% interval for mean(|model error| - |baseline error|); resamples whole days."""
    frame = pd.DataFrame({"d": diff.to_numpy(), "day": days.to_numpy()}).groupby("day")["d"].agg(["sum", "count"])
    rng = np.random.default_rng(SEED)
    pick = rng.integers(0, len(frame), size=(draws, len(frame)))
    means = frame["sum"].to_numpy()[pick].sum(axis=1) / frame["count"].to_numpy()[pick].sum(axis=1)
    return np.percentile(means, [2.5, 97.5])


def evaluate(valid, pred, label):
    rows = []
    for station, g in valid.assign(pred=pred).groupby("station_id"):
        g = g.dropna(subset=["seasonal"])
        if len(g) < 200:
            continue
        mae = {k: (g["actual"] - g[c]).abs().mean() for k, c in
               (("model", "pred"), ("persistence", "persistence"), ("seasonal", "seasonal"))}
        base = "persistence" if mae["persistence"] <= mae["seasonal"] else "seasonal"
        diff = (g["actual"] - g["pred"]).abs() - (g["actual"] - g[base]).abs()
        lo, hi = block_bootstrap(diff, g["target_time"].dt.floor("D"))
        rows.append({**label, "station_id": station, "n": len(g), **{f"{k}_MAE": v for k, v in mae.items()},
                     "best_baseline": base, "skill_%": 100 * (1 - mae["model"] / mae[base]),
                     "diff_CI_low": lo, "diff_CI_high": hi, "significant_gain": bool(hi < 0)})
    return rows


def main(root=ROOT, grid=GRID, feature_sets=FEATURE_SETS):
    out = Path(root) / "reports" / f"v2_1_validation_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    wide = station_wide(load_master(Path(root) / "data/processed_v2/airsense_v2_master_hourly.csv"))
    stations = list(wide["PM2.5"].columns)
    results, chosen, predictions = [], {}, []
    for pollutant, horizon in itertools.product(POLLUTANTS, HORIZONS):
        for feature_set in feature_sets:
            frames = [dataset(wide, s, i, pollutant, horizon, feature_set) for i, s in enumerate(stations)]
            cols = frames[0][1]
            data = pd.concat([f[0] for f in frames])
            train = data[data["target_time"] <= TRAIN_END]
            valid = data[(data["target_time"] > TRAIN_END) & (data["target_time"] <= VALID_END)]
            best = None
            for params in grid:
                model, pred = fit(train, valid, cols, params)
                score = (valid["actual"] - pred).abs().mean()
                if best is None or score < best[0]:
                    best = (score, params, model, pred, model.best_iteration)
            _, params, model, pred, trees = best
            chosen[f"{pollutant}_{horizon}h_{feature_set}"] = {**params, "trees": int(trees)}
            label = {"pollutant": pollutant, "horizon_h": horizon, "feature_set": feature_set}
            results += evaluate(valid, pred, label)
            if feature_set == "full":
                predictions.append(valid.assign(pred=pred, pollutant=pollutant, horizon_h=horizon)[
                    ["station_id", "pollutant", "horizon_h", "target_time", "actual", "pred", "persistence", "seasonal"]])
            print(f"{pollutant} {horizon:2}h {feature_set:10} validation MAE {best[0]:.3f} ({len(valid)} rows)")
    table = pd.DataFrame(results)
    table.to_csv(out / "validation_by_target.csv", index=False)
    pd.concat(predictions).to_csv(out / "validation_predictions_full.csv", index=False)
    (out / "chosen_hyperparameters.json").write_text(json.dumps(chosen, indent=2))
    summary = table.groupby("feature_set").agg(
        targets=("station_id", "size"), beat_baseline=("skill_%", lambda x: int((x > 0).sum())),
        significant=("significant_gain", "sum"), mean_skill_pct=("skill_%", "mean")).round(2)
    summary.to_csv(out / "feature_set_summary.csv")
    print("\nSummary by feature set (validation):\n", summary.to_string(), "\n\nSaved to", out)


if __name__ == "__main__":
    raise SystemExit("Run from a notebook: import airsense_v2_model as m2; m2.main()")
