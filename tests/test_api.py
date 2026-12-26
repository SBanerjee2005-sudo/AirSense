"""Tests for airsense_api.py using FastAPI TestClient with synthetic data and fake models."""
import sys
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import airsense_api
import airsense_v2_model as m2

TEST_STATIONS = ["site_1416", "site_309", "site_5129"]
ALL_VARS = ["PM2.5", "PM10", "AT", "RH", "WS", "WD", "RF", "BP", "SR", "NO2", "CO", "SO2", "Ozone"]


class FakeModel:
    def __init__(self, delta: float = 5.0) -> None:
        self.delta = delta

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.full(len(x), self.delta, dtype=float)


def _make_wide() -> dict[str, pd.DataFrame]:
    idx = pd.date_range("2026-03-01 00:00", "2026-03-20 23:00", freq="h")
    rng = np.random.default_rng(42)
    wide: dict[str, pd.DataFrame] = {}
    for var in ALL_VARS:
        data = {}
        for sid in TEST_STATIONS:
            if var == "PM2.5":
                vals = 40.0 + 10.0 * np.sin(np.arange(len(idx)) / 12.0)
            elif var == "PM10":
                vals = 80.0 + 15.0 * np.sin(np.arange(len(idx)) / 12.0)
            elif var == "CO":
                vals = np.full(len(idx), 0.8)
            else:
                vals = 30.0 + rng.random(len(idx)) * 10.0
            data[sid] = vals
        wide[var] = pd.DataFrame(data, index=idx)

    # Set site_309 to NaN at 2026-03-19 10:00 so empty forecast can be tested
    wide["PM2.5"].loc[pd.Timestamp("2026-03-19 10:00"), "site_309"] = np.nan
    wide["PM10"].loc[pd.Timestamp("2026-03-19 10:00"), "site_309"] = np.nan

    # Set site_1416 seasonal reference (origin - 18h for 6h horizon) to NaN to test NaN -> null
    origin = pd.Timestamp("2026-03-19 12:00")
    wide["PM2.5"].loc[origin - pd.Timedelta(hours=18), "site_1416"] = np.nan
    return wide


def _make_models_and_manifest(delta: float = 5.0):
    models = {}
    manifest_models = {}
    for pol in m2.POLLUTANTS:
        for h in m2.HORIZONS:
            key = f"{pol}_{h}h"
            models[key] = FakeModel(delta=delta)
            manifest_models[key] = {"features": ["now"], "file": f"{key}.json"}
    manifest = {
        "trained_through": "2026-02-28T23:00:00",
        "stations": TEST_STATIONS,
        "models": manifest_models,
    }
    return models, manifest


@pytest.fixture()
def client(tmp_path):
    wide = _make_wide()
    models, manifest = _make_models_and_manifest(delta=5.0)
    airsense_api.app.state.data_root = tmp_path
    airsense_api.app.state.wide = wide
    airsense_api.app.state.models = models
    airsense_api.app.state.manifest = manifest
    with TestClient(airsense_api.app) as test_client:
        yield test_client
    airsense_api.app.state.data_root = None
    airsense_api.app.state.wide = None
    airsense_api.app.state.models = None
    airsense_api.app.state.manifest = None


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["mode"] == "replay"
    assert body["data_start"] == "2026-03-01T00:00:00"
    assert body["data_end"] == "2026-03-20T23:00:00"
    assert body["trained_through"] == "2026-02-28T23:00:00"
    assert body["models"] == 6


def test_stations(client):
    resp = client.get("/stations")
    assert resp.status_code == 200
    stations = {s["id"]: s["name"] for s in resp.json()["stations"]}
    assert len(stations) == 11
    assert stations["site_1416"] == "Padmapukur"
    assert stations["site_309"] == "Victoria"
    assert stations["site_5129"] == "Bidhannagar"
    assert stations["site_6009"] == "Dasnagar"


def test_forecast_and_nan_to_null(client):
    resp = client.get("/forecast", params={"origin": "2026-03-19T12:00", "station": "site_1416"})
    assert resp.status_code == 200
    assert "NaN" not in resp.text and "Infinity" not in resp.text
    body = resp.json()
    assert body["mode"] == "replay"
    assert "not evidence of accuracy" in body["evaluation_note"]
    assert "indicative" in body["band_disclaimer"].lower()
    assert "not an official aqi" in body["band_disclaimer"].lower()
    assert len(body["forecasts"]) == 6
    pm25_6h = [r for r in body["forecasts"] if r["pollutant"] == "PM2.5" and r["horizon_h"] == 6][0]
    assert pm25_6h["seasonal_naive"] is None
    assert pm25_6h["indicative_band"]["indicative_category"] is not None
    assert len(body["freshness"]) == 1
    assert body["freshness"][0]["station_id"] == "site_1416"


def test_forecast_empty_returns_empty_list(client):
    resp = client.get("/forecast", params={"origin": "2026-03-19T10:00", "station": "site_309"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["forecasts"] == []


def test_aqi_endpoint(client):
    resp = client.get("/aqi", params={"station": "site_1416", "at": "2026-03-19T12:00"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["station_id"] == "site_1416"
    assert body["aqi"] is not None
    assert body["category"] is not None


def test_alerts_deduplication(tmp_path):
    wide = _make_wide()
    models, manifest = _make_models_and_manifest(delta=250.0)
    airsense_api.app.state.data_root = tmp_path
    airsense_api.app.state.wide = wide
    airsense_api.app.state.models = models
    airsense_api.app.state.manifest = manifest

    try:
        with TestClient(airsense_api.app) as c:
            first = c.post("/alerts", params={"origin": "2026-03-19T12:00", "station": "site_1416"})
            assert first.status_code == 200
            d1 = first.json()["decisions"]
            assert any(r["decision"] == "alert" for r in d1)
            assert "not an official aqi" in first.json()["band_disclaimer"].lower()

            second = c.post("/alerts", params={"origin": "2026-03-19T12:00", "station": "site_1416"})
            assert second.status_code == 200
            d2 = second.json()["decisions"]
            assert all(r["decision"] != "alert" for r in d2)
            assert any(r["decision"] == "suppressed" for r in d2)
    finally:
        airsense_api.app.state.data_root = None
        airsense_api.app.state.wide = None
        airsense_api.app.state.models = None
        airsense_api.app.state.manifest = None


@pytest.mark.parametrize(
    "bad_time",
    [
        "2026-03-19T12:30",
        "2026-03-19T12:00Z",
        "2026-03-19T12:00+05:30",
        "not-a-timestamp",
        "2020-01-01T00:00",
    ],
)
def test_bad_timestamps_return_422(client, bad_time):
    assert client.get("/forecast", params={"origin": bad_time}).status_code == 422
    assert client.get("/aqi", params={"station": "site_1416", "at": bad_time}).status_code == 422
    assert client.post("/alerts", params={"origin": bad_time}).status_code == 422


def test_unknown_station_returns_404(client):
    assert client.get("/forecast", params={"origin": "2026-03-19T12:00", "station": "site_9999"}).status_code == 404
    assert client.get("/aqi", params={"station": "site_9999", "at": "2026-03-19T12:00"}).status_code == 404
    assert client.post("/alerts", params={"origin": "2026-03-19T12:00", "station": "site_9999"}).status_code == 404
