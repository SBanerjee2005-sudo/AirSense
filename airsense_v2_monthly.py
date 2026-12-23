"""Step 19: month-by-month breakdown of the saved v2 final-test predictions.
Read-only and descriptive (post hoc): it trains nothing and changes no model.
Usage in Colab:  import airsense_v2_monthly as mo; mo.main()
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/content/drive/MyDrive/AirSense")
FINAL = ROOT / "reports" / "v2_final_evaluation"


def monthly_table(pred):
    pred = pred.dropna(subset=["actual", "pred", "persistence", "seasonal"]).copy()
    pred["month"] = pred["target_time"].dt.to_period("M").astype(str)
    pred["err_model"] = (pred["actual"] - pred["pred"]).abs()
    pred["err_persistence"] = (pred["actual"] - pred["persistence"]).abs()
    pred["err_seasonal"] = (pred["actual"] - pred["seasonal"]).abs()
    pred["bias"] = pred["pred"] - pred["actual"]
    g = pred.groupby(["pollutant", "horizon_h", "month"])
    t = g.agg(rows=("actual", "size"), mean_actual=("actual", "mean"), model_MAE=("err_model", "mean"),
              persistence_MAE=("err_persistence", "mean"), seasonal_MAE=("err_seasonal", "mean"),
              bias=("bias", "mean")).reset_index()
    best = t[["persistence_MAE", "seasonal_MAE"]].min(axis=1)
    t["skill_%"] = 100 * (1 - t["model_MAE"] / best)
    return t


def main(root=ROOT):
    final = Path(root) / "reports" / "v2_final_evaluation"
    pred = pd.read_csv(final / "final_test_predictions.csv", parse_dates=["target_time"])
    t = monthly_table(pred)
    out = Path(root) / "reports" / "v2_monthly_breakdown"
    out.mkdir(parents=True, exist_ok=True)
    t.round(3).to_csv(out / "monthly_by_pollutant_horizon.csv", index=False)

    wide = t.pivot_table(index=["pollutant", "horizon_h"], columns="month", values="skill_%").round(1)
    wide.to_csv(out / "monthly_skill_matrix.csv")
    print("Skill over the better baseline (%), all stations pooled, by month:\n", wide.to_string())
    print("\nMonths where the model is not better than the better baseline:",
          int((t["skill_%"] <= 0).sum()), "of", len(t))

    fig, ax = plt.subplots(figsize=(11, 4.5))
    im = ax.imshow(wide.to_numpy(), cmap="RdYlGn", vmin=-20, vmax=20, aspect="auto")
    ax.set_xticks(range(len(wide.columns)), wide.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(wide)), [f"{p} {h}h" for p, h in wide.index])
    for i in range(wide.shape[0]):
        for j in range(wide.shape[1]):
            ax.text(j, i, f"{wide.iat[i, j]:.0f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, label="Skill over the better baseline (%)")
    ax.set_title("v2 final test: skill by month (post-hoc, descriptive)")
    plt.tight_layout()
    plt.savefig(out / "monthly_skill_heatmap.png", dpi=130)
    print("\nSaved to", out)


if __name__ == "__main__":
    raise SystemExit("Run from a notebook: import airsense_v2_monthly as mo; mo.main()")
