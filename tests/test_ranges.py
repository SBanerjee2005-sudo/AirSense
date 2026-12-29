import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import airsense_v2_final as f
import airsense_v2_intervals as iv
import airsense_v2_ranges as ranges

VARIABLES = ["PM2.5", "PM10", "AT", "RH", "WS", "WD", "RF", "BP", "SR", "NO2", "CO", "SO2", "Ozone"]


def make_wide():
    index = pd.date_range("2025-03-01", periods=600, freq="h")
    rng = np.random.default_rng(1)
    return {v: pd.DataFrame(20 + 10 * rng.random((len(index), 3)), index=index, columns=["s1", "s2", "s3"])
            for v in VARIABLES}


def make_folder(wide, folder):
    data, cols = f.build(wide, "PM2.5", 6)
    for side, alpha in zip(("low", "high"), iv.QUANTILES):
        model = iv.fit_quantile(data, cols, {"trees": 10, "max_depth": 3, "min_child_weight": 5}, alpha)
        model.save_model(str(folder / f"PM2.5_6h_{side}.json"))
    (folder / "settings.json").write_text(json.dumps({"models": {"PM2.5_6h": {"margin": 0.5, "features": cols}}}))


def one_forecast(origin):
    return pd.DataFrame([{"station_id": "s2", "pollutant": "PM2.5", "horizon_h": 6, "origin": origin}])


def test_range_is_ordered_and_ignores_the_future(tmp_path):
    wide = make_wide()
    make_folder(wide, tmp_path)
    loaded = ranges.load_ranges(tmp_path)
    origin = wide["PM2.5"].index[500]
    before = ranges.add_ranges(wide, loaded, one_forecast(origin))
    assert 0 <= before["low"].iloc[0] <= before["high"].iloc[0]
    changed = {v: df.copy() for v, df in wide.items()}
    for df in changed.values():
        df.loc[df.index > origin] = 999.0
    after = ranges.add_ranges(changed, loaded, one_forecast(origin))
    pd.testing.assert_frame_equal(before, after)


def test_missing_range_models_give_none(tmp_path):
    assert ranges.load_ranges(tmp_path) is None
