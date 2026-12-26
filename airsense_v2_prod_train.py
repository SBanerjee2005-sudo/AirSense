"""Train the production v2 models on ALL available data and save them.
These models have no held-out evaluation. Expected skill comes from the v2 final test,
which used models fit on train + validation only. Usage in Colab:
    import airsense_v2_prod_train as pt; pt.main()
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

import airsense_v2_final as f
import airsense_v2_model as m2

ROOT = f.ROOT


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(root=ROOT, rules_path=None, out_dir=None):
    root = Path(root)
    rules = json.loads(Path(rules_path or f.OUT / "rules.json").read_text())
    chosen = rules["hyperparameters"]
    out = Path(out_dir) if out_dir else root / "data" / "models_v2_prod"
    out.mkdir(parents=True, exist_ok=False)

    master = f.read_master(root, pd.Timestamp("2100-01-01"))
    end = master["timestamp"].max()
    wide = f.wide_tables(master, end)
    stations = list(wide["PM2.5"].columns)

    models = {}
    for pollutant in m2.POLLUTANTS:
        for horizon in m2.HORIZONS:
            data, cols = f.build(wide, pollutant, horizon)
            p = chosen[f"{pollutant}_{horizon}h_full"]
            model = f.fit_fixed(data, cols, p, p["trees"])
            key = f"{pollutant}_{horizon}h"
            path = out / f"{key}.json"
            model.save_model(str(path))
            models[key] = {"file": path.name, "features": cols, "training_rows": int(len(data)),
                           "hyperparameters": p, "sha256": sha256(path)}
            print(f"{key}: trained on {len(data)} rows")

    manifest = {
        "name": "AIRSENSE_V2_PRODUCTION", "created": datetime.now().isoformat(),
        "trained_through": str(end), "stations": stations, "models": models,
        "evaluation_note": "No held-out evaluation exists for these models. Expected performance comes "
                           "from the v2 final test, where models were fit on data to 2026-03-31 only.",
        "frozen_rules_script_sha256": rules["script_sha256"]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("\nSaved", len(models), "models to", out)


if __name__ == "__main__":
    raise SystemExit("Run from a notebook: import airsense_v2_prod_train as pt; pt.main()")
