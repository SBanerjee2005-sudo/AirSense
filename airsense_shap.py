"""Step 7: SHAP explanations on validation data only.
Needs airsense_c9.py and airsense_final.py in the same folder. Changes no models.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

import airsense_c9 as c9
import airsense_final as f


def validation_inputs(master, station, horizon):
    start = pd.Timestamp("2025-06-24 08:00")
    X, _, _ = f.windows(f.paired_series(master, station), horizon,
                        lambda first, last: first > start and last <= c9.CUTOFF)
    return X


def explain(model, scaler_rows, X, channel):
    """Mean |SHAP| in ug/m3, shape (24 hours, 2 pollutants), averaged over all leads."""
    center = scaler_rows["center_value"].to_numpy()
    scale = scaler_rows["scale_value"].to_numpy()
    scaled = X.astype("float32")
    scaled -= center
    scaled /= scale
    data = xgb.DMatrix(scaled.reshape(len(X), -1))
    # One regressor per (lead, pollutant), ordered lead first
    estimators = model.estimators_[channel::2]
    total = np.zeros(48)
    for est in estimators:
        booster = est.get_booster()
        contrib = booster.predict(data, pred_contribs=True)
        # SHAP values plus the base value must add up to the prediction
        assert np.allclose(contrib.sum(axis=1), booster.predict(data), atol=1e-3)
        total += np.abs(contrib[:, :-1]).mean(axis=0)
    return (total / len(estimators) * scale[channel]).reshape(24, 2)


def main(out=None):
    out = out or c9.ROOT / "reports/explainability_v1"
    out.mkdir(parents=True, exist_ok=True)
    scalers = pd.read_csv(c9.VAL / "scaler_object_mapping.csv")
    models = f.load_models()
    master = f.load_master(until=c9.CUTOFF)

    fig, axes = plt.subplots(3, 2, figsize=(14, 11))
    rows = []
    for ax, (cid, station, horizon, pollutant) in zip(axes.ravel(), f.CANDIDATES):
        channel = f.POLLUTANTS.index(pollutant)
        sc = scalers[scalers["station_id"] == station].set_index("pollutant").loc[f.POLLUTANTS]
        imp = explain(models[station, horizon], sc,
                      validation_inputs(master, station, horizon), channel)
        total = imp.sum()
        rows.append({"candidate_id": cid,
                     "latest_hour_%": 100 * imp[-1].sum() / total,
                     "last_6_hours_%": 100 * imp[-6:].sum() / total,
                     "same_pollutant_%": 100 * imp[:, channel].sum() / total})
        hours_ago = np.arange(24, 0, -1)
        for c, name in enumerate(f.POLLUTANTS):
            ax.plot(hours_ago, imp[:, c], label=f"{name} input", marker=".")
        ax.set_title(f"{cid}: {station}, {horizon} h, predicting {pollutant}")
        ax.set_xlabel("Input age (1 = latest hour)")
        ax.set_ylabel("Mean |SHAP| (ug/m3)")
        ax.invert_xaxis()
        ax.legend()

    plt.tight_layout()
    plt.savefig(out / "shap_by_hour.png", dpi=130)
    table = pd.DataFrame(rows)
    table.to_csv(out / "shap_summary.csv", index=False)
    print(table.round(1).to_string(index=False))
    print("\nSaved to", out)


if __name__ == "__main__":
    main()
