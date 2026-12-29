"""80% forecast ranges, step A: train and calibrate. Never loads data after 2026-03-31.

Quantile models (10th and 90th percentile of the change) are fit on the training period. Their ranges are
then widened or narrowed on the validation period (split conformal calibration). The frozen scripts are
imported, not edited. Usage in Colab:
    import airsense_v2_intervals as iv; iv.main()
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

import airsense_v2_final as f
import airsense_v2_model as m2

COVERAGE = 0.80
QUANTILES = (0.10, 0.90)


def fit_quantile(train, cols, params, alpha):
    model = xgb.XGBRegressor(
        objective="reg:quantileerror", quantile_alpha=alpha, tree_method="hist",
        n_estimators=params["trees"] + 1, learning_rate=0.05, subsample=0.85, colsample_bytree=0.8,
        reg_lambda=5, random_state=42, max_depth=params["max_depth"],
        min_child_weight=params["min_child_weight"])
    model.fit(train[cols], train["actual"] - train["persistence"], verbose=False)
    return model


def raw_range(low_model, high_model, rows, cols):
    a = rows["persistence"].to_numpy() + low_model.predict(rows[cols])
    b = rows["persistence"].to_numpy() + high_model.predict(rows[cols])
    return np.minimum(a, b), np.maximum(a, b)


def margin(low, high, actual, coverage=COVERAGE):
    """How much to widen (or narrow, if negative) each side to reach the coverage on these rows."""
    miss = np.maximum(low - actual, actual - high)
    level = min(1.0, np.ceil((len(miss) + 1) * coverage) / len(miss))
    return float(np.quantile(miss, level, method="higher"))


def apply_margin(low, high, q):
    mid = (low + high) / 2
    return np.clip(np.minimum(low - q, mid), 0, None), np.clip(np.maximum(high + q, mid), 0, None)


def covered(low, high, actual):
    return float(100 * np.mean((actual >= low) & (actual <= high)))


def main(root=f.ROOT):
    root = Path(root)
    rules = json.loads((root / "reports" / "v2_final_evaluation" / "rules.json").read_text())
    assert rules["model_script_sha256"] == f.sha256(m2.__file__), "Model script differs from the frozen one"
    out = root / "reports" / f"v2_intervals_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)

    wide = f.wide_tables(f.read_master(root, m2.VALID_END), m2.VALID_END)  # no test months loaded
    rows, settings = [], {}
    for pollutant in m2.POLLUTANTS:
        for horizon in m2.HORIZONS:
            data, cols = f.build(wide, pollutant, horizon)
            train = data[data["target_time"] <= m2.TRAIN_END]
            valid = data[(data["target_time"] > m2.TRAIN_END) & (data["target_time"] <= m2.VALID_END)]
            params = rules["hyperparameters"][f"{pollutant}_{horizon}h_full"]
            low_model, high_model = (fit_quantile(train, cols, params, a) for a in QUANTILES)
            key = f"{pollutant}_{horizon}h"
            low_model.save_model(str(out / f"{key}_low.json"))
            high_model.save_model(str(out / f"{key}_high.json"))
            low, high = raw_range(low_model, high_model, valid, cols)
            actual = valid["actual"].to_numpy()
            q = margin(low, high, actual)
            new_low, new_high = apply_margin(low, high, q)
            settings[key] = {"margin": q, "features": cols}
            rows.append({"pollutant": pollutant, "horizon_h": horizon, "rows": len(valid),
                         "coverage_before_%": round(covered(low, high, actual), 1), "margin": round(q, 2),
                         "coverage_after_%": round(covered(new_low, new_high, actual), 1),
                         "median_width": round(float(np.median(new_high - new_low)), 1)})
            print(f"{key} done")
    table = pd.DataFrame(rows)
    table.to_csv(out / "calibration_validation.csv", index=False)
    (out / "settings.json").write_text(json.dumps({"coverage": COVERAGE, "models": settings}, indent=2))
    print("\nValidation (used for calibration, so 'after' is about 80 by construction):")
    print(table.to_string(index=False))
    print("\nSaved to", out)
    return out


if __name__ == "__main__":
    raise SystemExit("Run from a notebook: import airsense_v2_intervals as iv; iv.main()")
