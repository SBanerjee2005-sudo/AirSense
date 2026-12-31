import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import airsense_v2_explain as why
import airsense_v2_final as f
import airsense_v2_infer as infer

VARIABLES = ["PM2.5", "PM10", "AT", "RH", "WS", "WD", "RF", "BP", "SR", "NO2", "CO", "SO2", "Ozone"]


def setup():
    index = pd.date_range("2025-03-01", periods=600, freq="h")
    rng = np.random.default_rng(2)
    wide = {v: pd.DataFrame(20 + 10 * rng.random((len(index), 3)), index=index, columns=["s1", "s2", "s3"])
            for v in VARIABLES}
    data, cols = f.build(wide, "PM2.5", 6)
    model = f.fit_fixed(data, cols, {"max_depth": 3, "min_child_weight": 5}, 20)
    manifest = {"stations": ["s1", "s2", "s3"], "models": {"PM2.5_6h": {"features": cols}}}
    return wide, {"PM2.5_6h": model}, manifest, index[500]


def test_parts_add_up_to_the_forecast():
    wide, models, manifest, origin = setup()
    result = why.explain(wide, models, manifest, "s2", "PM2.5", 6, origin)
    cols = manifest["models"]["PM2.5_6h"]["features"]
    row, last, _ = infer.origin_features(wide, "s2", 1, "PM2.5", 6, origin, cols)
    predicted = float(models["PM2.5_6h"].predict(row)[0])
    assert abs(result["change"] - predicted) < 1e-3
    assert abs(result["typical_change"] + sum(result["pushes"].values()) - predicted) < 1e-3
    assert result["last_reading"] == last


def test_sentence_names_the_strongest_group():
    result = {"last_reading": 40.0, "change": 12.0, "typical_change": 1.0,
              "pushes": {"Weather": 8.0, "Gases": -1.0}}
    text = why.sentence(result, "PM2.5", 6)
    assert "rise by about 12" in text and "**weather**" in text and "up" in text
