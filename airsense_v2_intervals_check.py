"""80% forecast ranges, step B: check the saved ranges on April to 8 November 2026.

This period was already used once by the point-forecast final test, so this is a later (post hoc) check.
Nothing is tuned on it. A simple baseline range is built the same way for comparison: a fixed spread
around "last reading" or "day before", taken from the training period, calibrated on validation.
Usage in Colab:
    import airsense_v2_intervals_check as ck; ck.main()
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

import airsense_v2_final as f
import airsense_v2_intervals as iv
import airsense_v2_model as m2


def interval_score(low, high, actual, coverage=iv.COVERAGE):
    """Lower is better: the width, plus a penalty for every value that falls outside."""
    alpha = 1 - coverage
    outside = np.maximum(low - actual, 0) + np.maximum(actual - high, 0)
    return float(np.mean(high - low + (2 / alpha) * outside))


def baseline_range(train, valid, test, column):
    change = (train["actual"] - train[column]).dropna()
    lo_q, hi_q = np.quantile(change, iv.QUANTILES)
    v = valid.dropna(subset=[column])
    q = iv.margin((v[column] + lo_q).to_numpy(), (v[column] + hi_q).to_numpy(), v["actual"].to_numpy())
    val = iv.apply_margin((v[column] + lo_q).to_numpy(), (v[column] + hi_q).to_numpy(), q)
    low, high = iv.apply_margin((test[column] + lo_q).to_numpy(), (test[column] + hi_q).to_numpy(), q)
    return interval_score(*val, v["actual"].to_numpy()), low, high


def main(root=f.ROOT, folder=None):
    root = Path(root)
    folder = Path(folder) if folder else sorted((root / "reports").glob("v2_intervals_*"))[-1]
    settings = json.loads((folder / "settings.json").read_text())["models"]
    wide = f.wide_tables(f.read_master(root, f.TEST_END), f.TEST_END)
    rows, detail = [], []
    for pollutant in m2.POLLUTANTS:
        for horizon in m2.HORIZONS:
            key = f"{pollutant}_{horizon}h"
            data, cols = f.build(wide, pollutant, horizon)
            assert cols == settings[key]["features"], "Features differ from step A"
            train = data[data["target_time"] <= m2.TRAIN_END]
            valid = data[(data["target_time"] > m2.TRAIN_END) & (data["target_time"] <= m2.VALID_END)]
            test = data[(data["target_time"] > m2.VALID_END) & (data["target_time"] <= f.TEST_END)]
            test = test.dropna(subset=["seasonal"])  # same rows for the model and the baseline
            models = []
            for side in ("low", "high"):
                model = xgb.XGBRegressor()
                model.load_model(str(folder / f"{key}_{side}.json"))
                models.append(model)
            low, high = iv.apply_margin(*iv.raw_range(*models, test, cols), settings[key]["margin"])
            actual = test["actual"].to_numpy()
            # the baseline type is picked on validation, not on the checked months
            options = {c: baseline_range(train, valid, test, c) for c in ("persistence", "seasonal")}
            name = min(options, key=lambda c: options[c][0])
            _, base_low, base_high = options[name]
            top = actual >= np.quantile(actual, 0.9)
            mine, base = interval_score(low, high, actual), interval_score(base_low, base_high, actual)
            rows.append({"pollutant": pollutant, "horizon_h": horizon, "rows": len(test),
                         "coverage_%": round(iv.covered(low, high, actual), 1),
                         "coverage_top10_%": round(iv.covered(low[top], high[top], actual[top]), 1),
                         "width": round(float(np.median(high - low)), 1),
                         "base": name,
                         "base_coverage_%": round(iv.covered(base_low, base_high, actual), 1),
                         "base_width": round(float(np.median(base_high - base_low)), 1),
                         "score_gain_%": round(100 * (1 - mine / base), 1)})
            detail.append(pd.DataFrame({"month": test["target_time"].dt.strftime("%Y-%m"),
                                        "key": key, "inside": (actual >= low) & (actual <= high)}))
            print(f"{key} done")
    table = pd.DataFrame(rows)
    table.to_csv(folder / "later_check_by_target.csv", index=False)
    monthly = (pd.concat(detail).pivot_table(index="month", columns="key", values="inside", aggfunc="mean") * 100).round(1)
    monthly.to_csv(folder / "later_check_coverage_by_month.csv")
    print("\nLater check, April to 8 November 2026 (target coverage 80%):")
    print(table.to_string(index=False))
    print("\nCoverage % by month:")
    print(monthly.to_string())
    print("\nSaved to", folder)


if __name__ == "__main__":
    raise SystemExit("Run from a notebook: import airsense_v2_intervals_check as ck; ck.main()")
