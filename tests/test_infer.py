"""Tests for the inference module, run on synthetic data."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import airsense_v2_final as f
import airsense_v2_infer as inf
import airsense_v2_model as m2
import airsense_v2_prod_train as pt

VARS = ["AT", "RH", "WS", "WD", "RF", "BP", "SR", "NO2", "CO", "SO2", "Ozone"]


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    (root / "data/processed_v2").mkdir(parents=True)
    ts = pd.date_range("2025-01-01", "2025-06-30 23:00", freq="h")
    rng = np.random.default_rng(3)
    frames = []
    for s in ("site_1", "site_2", "site_3"):
        base = 50 + 30 * np.sin(np.arange(len(ts)) / 12) + np.cumsum(rng.normal(0, 1, len(ts))) * 0.2
        d = pd.DataFrame({"station_id": s, "timestamp": ts, "PM2.5": np.abs(base + rng.normal(0, 5, len(ts))),
                          "PM10": np.abs(base * 1.8 + rng.normal(0, 9, len(ts)))})
        for v in VARS:
            d[v] = rng.random(len(ts)) * 100
        d.loc[rng.random(len(d)) < 0.03, ["PM2.5", "PM10"]] = np.nan
        frames.append(d)
    pd.concat(frames).to_csv(root / "data/processed_v2/airsense_v2_master_hourly.csv", index=False)
    f.OUT = root / "reports" / "v2_final_evaluation"
    f.OUT.mkdir(parents=True)
    chosen = {f"{p}_{h}h_full": {"max_depth": 3, "min_child_weight": 5, "trees": 8}
              for p in m2.POLLUTANTS for h in m2.HORIZONS}
    (f.OUT / "rules.json").write_text(json.dumps({"hyperparameters": chosen, "script_sha256": "test"}))
    pt.main(root, out_dir=root / "models")
    models, manifest = inf.load_models(root / "models")
    wide = inf.load_wide(root)
    return root, wide, models, manifest


def test_features_match_training_rows(project):
    root, wide, models, manifest = project
    for pollutant, horizon in (("PM2.5", 6), ("PM10", 24)):
        data, cols = f.build(wide, pollutant, horizon)
        assert cols == manifest["models"][f"{pollutant}_{horizon}h"]["features"]
        for station_code in (0, 2):
            station = manifest["stations"][station_code]
            rows = data[data["station_id"] == station]
            for origin in rows.index[[300, 1500, 2500]]:
                x, persistence, seasonal = inf.origin_features(wide, station, station_code, pollutant, horizon, origin, cols)
                expected = rows.loc[[origin], cols]
                np.testing.assert_allclose(x.to_numpy(float), expected.to_numpy(float), equal_nan=True, rtol=1e-9)
                assert persistence == rows.loc[origin, "persistence"]


def test_forecast_ignores_the_future(project):
    root, wide, models, manifest = project
    origin = pd.Timestamp("2025-04-10 12:00")
    before = inf.forecast(wide, models, manifest, origin)
    changed = {v: df.copy() for v, df in wide.items()}
    for df in changed.values():
        df.loc[origin + pd.Timedelta(hours=1):] = 9999.0
    after = inf.forecast(changed, models, manifest, origin)
    pd.testing.assert_frame_equal(before, after)


def test_forecast_shape_and_values(project):
    root, wide, models, manifest = project
    out = inf.forecast(wide, models, manifest, pd.Timestamp("2025-05-01 06:00"), stations=["site_2"])
    assert len(out) == 6 and (out["forecast"] >= 0).all()
    assert set(out["horizon_h"]) == {6, 12, 24}
    assert (out["target_time"] == out["origin"] + pd.to_timedelta(out["horizon_h"], unit="h")).all()


def test_freshness_flags_stale_station(project):
    root, wide, models, manifest = project
    now = pd.Timestamp("2025-05-01 06:00")
    stale = {v: df.copy() for v, df in wide.items()}
    stale["PM2.5"].loc[now - pd.Timedelta(hours=20):now, "site_3"] = np.nan
    table = inf.freshness(stale, now).set_index("station_id")
    assert table.loc["site_3", "stale"] and not table.loc["site_1", "stale"]
