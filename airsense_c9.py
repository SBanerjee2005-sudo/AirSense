"""C.9: how do QC-flagged periods affect validation errors?
Reads saved validation results and the C.8 register. Never loads models or test data.
It writes only to a new, timestamped report folder.
"""
import hashlib
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/content/drive/MyDrive/AirSense")
VAL = ROOT / "reports/model_selection/step12E473_validation_inference_residuals_v1_20261112_061326"
C8 = ROOT / "reports/data_quality/step12E473C8_consolidated_qc_disposition_v2_20261112_181941_561144"
PRED = "validation_predictions_and_residuals_original_units_long.csv"
CUTOFF = pd.Timestamp("2025-07-29 03:00")
# D08 (cutoff artefact), D09 and D10 (source checks) are not suspect-data windows
FLAG_IDS = [f"C8-D0{i}" for i in range(1, 8)]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_predictions(folder):
    path = folder / PRED
    inventory = pd.read_csv(folder / "output_artifact_inventory.csv")
    expected = inventory.loc[inventory["file_name"] == PRED, "sha256"]
    assert len(expected) == 1, "Prediction file is not listed in the inventory"
    assert sha256(path) == expected.iloc[0], "Prediction file has changed since it was saved"
    df = pd.read_csv(path)
    df = df[df["is_candidate_pollutant"].astype(str).str.lower() == "true"].copy()
    df["target_timestamp"] = pd.to_datetime(df["target_timestamp"])
    assert df["target_timestamp"].max() <= CUTOFF, "Rows found after the validation cutoff"
    return df


def load_flags(folder):
    reg = pd.read_csv(folder / "consolidated_qc_disposition_register_v2.csv", encoding="utf-8-sig")
    reg = reg[reg["decision_id"].isin(FLAG_IDS)]
    assert len(reg) == len(FLAG_IDS), "Some expected decisions are missing"
    flags = []
    for _, r in reg.iterrows():
        # "companion PM2.5" in D07 is context, not a flagged channel
        text = r["pollutant_or_channel"].split("companion")[0]
        flags.append({
            "decision_id": r["decision_id"],
            "station": re.search(r"site_(\d+)", r["station"]).group(1),
            "pollutants": re.findall(r"PM10|PM2\.5", text),
            # Assumption: an hourly target is flagged if its hour touches the window
            "start": pd.Timestamp(r["period_start_IST"]).floor("h"),
            "end": pd.Timestamp(r["period_end_IST"]).floor("h")})
    return flags


def mark(df, flags):
    station = df["station_id"].astype(str).str.extract(r"(\d+)$")[0]
    df["flag_ids"] = ""
    for f in flags:
        hit = ((station == f["station"]) & df["pollutant"].isin(f["pollutants"])
               & df["target_timestamp"].between(f["start"], f["end"]))
        df.loc[hit, "flag_ids"] += f["decision_id"] + " "
    df["flagged"] = df["flag_ids"] != ""
    return df


def metrics(d):
    error = d["actual_ug_m3"] - d["predicted_ug_m3"]
    return {"forecasts": len(d), "unique_hours": d["target_timestamp"].nunique(),
            "MAE": error.abs().mean(), "RMSE": np.sqrt((error ** 2).mean()),
            "bias_actual_minus_pred": error.mean()}


def analyse(df):
    impact, per_flag = [], []
    for candidate, d in df.groupby("candidate_id"):
        for label, part in (("all", d), ("without_flagged", d[~d["flagged"]]),
                            ("flagged_only", d[d["flagged"]])):
            if len(part):
                impact.append({"candidate_id": candidate, "subset": label, **metrics(part)})
        total_sq = (d["squared_error_ug_m3"]).sum()
        for flag in sorted({x for ids in d["flag_ids"] for x in ids.split()}):
            part = d[d["flag_ids"].str.contains(flag)]
            per_flag.append({
                "candidate_id": candidate, "decision_id": flag, **metrics(part),
                "runs_touched": part["run_number"].nunique(),
                "share_of_squared_error_%": 100 * part["squared_error_ug_m3"].sum() / total_sq})
    return pd.DataFrame(impact), pd.DataFrame(per_flag)


def main(val=VAL, c8=C8, out_root=ROOT / "reports/data_quality"):
    df = mark(load_predictions(val), load_flags(c8))
    impact, per_flag = analyse(df)

    saved = pd.read_csv(val / "candidate_selected_pollutant_residual_summary.csv")
    check = impact[impact["subset"] == "all"].merge(saved, on="candidate_id", suffixes=("", "_saved"))
    assert len(check) == len(saved), "Candidate list does not match the saved summary"
    assert np.allclose(check["MAE"], check["MAE_ug_m3"], rtol=1e-5), "MAE does not reproduce"

    out = out_root / f"step12E473C9_qc_impact_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    impact.to_csv(out / "c9_candidate_impact.csv", index=False)
    per_flag.to_csv(out / "c9_per_flag_impact.csv", index=False)
    df[df["flagged"]].to_csv(out / "c9_flagged_forecasts.csv", index=False)

    print("Checks passed: file hash, cutoff, saved MAE reproduced\n")
    print(impact.round(3).to_string(index=False))
    print("\nPer flag:")
    print(per_flag.round(3).to_string(index=False) if len(per_flag) else "No overlaps")
    print("\nSaved to", out)


if __name__ == "__main__":
    main()
