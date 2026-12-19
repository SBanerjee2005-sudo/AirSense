"""Step 3: model vs persistence and seasonal naive on identical validation rows.
Needs airsense_c9.py in the same folder. Never loads models or test arrays.
"""
from datetime import datetime

import numpy as np
import pandas as pd

import airsense_c9 as c9

MASTER = c9.ROOT / "data/processed/airsense_master_observations.csv"
HOUR = pd.Timedelta(hours=1)


def load_observed(path):
    m = pd.read_csv(path, usecols=["station_id", "parameter_name", "collected_at", "value"])
    m["collected_at"] = pd.to_datetime(m["collected_at"])
    m = m[m["collected_at"] <= c9.CUTOFF]  # drop later (test period) rows at once
    return m.set_index(["station_id", "parameter_name", "collected_at"])["value"]


def lookup(observed, df, times):
    keys = pd.MultiIndex.from_arrays([df["station_id"], df["pollutant"], times])
    return observed.reindex(keys).to_numpy()


def add_baselines(df, observed):
    start = pd.to_datetime(df["target_start"])
    lead = (df["target_timestamp"] - start) / HOUR + 1
    assert (lead == df["lead_hour"]).all(), "lead_hour does not match target_start"
    actual = lookup(observed, df, df["target_timestamp"])
    assert np.allclose(actual, df["actual_ug_m3"], atol=0.01), "Actuals differ from master"
    df["persistence"] = lookup(observed, df, start - HOUR)  # last hour the model saw
    df["seasonal"] = lookup(observed, df, df["target_timestamp"] - 24 * HOUR)
    return df


def compare(df):
    rows = []
    for candidate, d in df.groupby("candidate_id"):
        for label, part in (("all", d), ("without_flagged", d[~d["flagged"]])):
            same = part.dropna(subset=["persistence", "seasonal"])
            mae = {name: (same["actual_ug_m3"] - same[col]).abs().mean()
                   for name, col in (("model", "predicted_ug_m3"),
                                     ("persistence", "persistence"),
                                     ("seasonal", "seasonal"))}
            best = min(mae["persistence"], mae["seasonal"])
            rows.append({"candidate_id": candidate, "subset": label, "rows": len(same),
                         "dropped": len(part) - len(same), **mae,
                         "gain_vs_best_%": 100 * (1 - mae["model"] / best)})
    return pd.DataFrame(rows)


def main(val=c9.VAL, c8=c9.C8, master=MASTER, out_root=c9.ROOT / "reports/model_selection"):
    df = c9.mark(c9.load_predictions(val), c9.load_flags(c8))
    result = compare(add_baselines(df, load_observed(master)))
    out = out_root / f"baseline_comparison_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    result.to_csv(out / "baseline_comparison.csv", index=False)
    print(result.round(3).to_string(index=False))
    print("\nSaved to", out)


if __name__ == "__main__":
    main()
