"""Step 18: SHAP explanations for the v2 models, on validation data only.
Refits each model on the training period with the frozen settings (the pre-flight showed this
reproduces the validation forecasts exactly), then explains its validation predictions.
Never loads the final-test months. Usage in Colab:
    import airsense_v2_shap as sh; sh.main()
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

import airsense_v2_final as f
import airsense_v2_model as m2

GROUPS = {
    "Latest reading": ["now"],
    "Recent history": ["lag1", "lag2", "lag3", "lag6", "lag12", "lag24", "mean24", "std24"],
    "Seasonal reference (earlier days)": ["seas1", "seas2", "seas_mean7", "seas1_minus_now", "anomaly_vs_yesterday"],
    "Other particle size": ["other_pm_now"],
    "Other stations": ["network_now", "network_mean24"],
    "Calendar": ["target_hour_sin", "target_hour_cos", "target_dow", "target_doy_sin", "target_doy_cos"],
    "Station identity": ["station"],
    "Weather": ["AT", "RH", "WS", "WD_sin", "WD_cos", "RF", "RF6", "RF24", "BP", "BP_d6", "SR"],
    "Gases": ["NO2", "CO", "SO2", "Ozone"],
}


def explain_model(model, valid, cols):
    """Mean absolute SHAP value per feature, in ug/m3 of predicted change."""
    data = xgb.DMatrix(valid[cols])
    booster = model.get_booster()
    contrib = booster.predict(data, pred_contribs=True)
    # SHAP values plus the base value must add up to the model's raw prediction
    assert np.allclose(contrib.sum(axis=1), booster.predict(data, output_margin=True), atol=1e-2)
    return pd.Series(np.abs(contrib[:, :-1].astype("float64")).mean(axis=0), index=cols)


def main(root=f.ROOT, rules_path=None):
    root = Path(root)
    rules = json.loads(Path(rules_path or f.OUT / "rules.json").read_text())
    chosen = rules["hyperparameters"]
    wide = f.wide_tables(f.read_master(root, m2.VALID_END), m2.VALID_END)  # no test months loaded
    out = root / "reports" / "v2_explainability"
    out.mkdir(parents=True, exist_ok=True)

    per_feature, per_group = [], []
    for pollutant in m2.POLLUTANTS:
        for horizon in m2.HORIZONS:
            data, cols = f.build(wide, pollutant, horizon)
            train = data[data["target_time"] <= m2.TRAIN_END]
            valid = data[(data["target_time"] > m2.TRAIN_END) & (data["target_time"] <= m2.VALID_END)]
            p = chosen[f"{pollutant}_{horizon}h_full"]
            model = f.fit_fixed(train, cols, p, p["trees"])
            imp = explain_model(model, valid, cols)
            label = f"{pollutant} {horizon}h"
            per_feature.append(imp.rename(label))
            total = imp.sum()
            assert set(imp.index) <= {c for names in GROUPS.values() for c in names}, "A feature is missing from the groups"
            if total <= 0:
                print(f"  warning: {pollutant} {horizon}h model has no splits; shares left empty")
                shares = {g: np.nan for g in GROUPS}
            else:
                shares = {g: 100 * imp[[c for c in names if c in imp.index]].sum() / total for g, names in GROUPS.items()}
                assert abs(sum(shares.values()) - 100) < 1e-3
            per_group.append(pd.Series(shares, name=label))
            print(f"{label}: explained {len(valid)} validation forecasts")

    features = pd.concat(per_feature, axis=1)
    groups = pd.concat(per_group, axis=1).T
    features.to_csv(out / "shap_v2_by_feature.csv")
    groups.round(1).to_csv(out / "shap_v2_group_shares.csv")
    top = {label: ", ".join(features[label].nlargest(4).index) for label in features.columns}
    pd.Series(top, name="top_4_features").to_csv(out / "shap_v2_top_features.csv")

    ax = groups.iloc[::-1].plot(kind="barh", stacked=True, figsize=(11, 6), width=0.75, colormap="tab20")
    ax.set_xlabel("Share of total absolute SHAP importance (%), validation data")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    ax.set_title("What the v2 models rely on")
    plt.tight_layout()
    plt.savefig(out / "shap_v2_groups.png", dpi=130)

    print("\nGroup shares (%):\n", groups.round(1).to_string())
    print("\nTop features:\n", pd.Series(top).to_string())
    print("\nSaved to", out)


if __name__ == "__main__":
    raise SystemExit("Run from a notebook: import airsense_v2_shap as sh; sh.main()")
