"""FastAPI replay service for AirSense PM2.5 / PM10 forecasting.

Replay mode only: forecasts are computed using historical observations up to the
requested origin timestamp. Not a real-time service.
"""
from contextlib import asynccontextmanager
import math
import os
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
import numpy as np
import pandas as pd

import airsense_v2_alerts as alerts
import airsense_v2_aqi as aqi
import airsense_v2_infer as infer

STATIONS: dict[str, str] = {
    "site_1416": "Padmapukur",
    "site_296": "Rabindra Bharati University",
    "site_309": "Victoria",
    "site_5101": "Belur Math",
    "site_5110": "Fort William",
    "site_5111": "Jadavpur",
    "site_5126": "Rabindra Sarobar",
    "site_5129": "Bidhannagar",
    "site_5238": "Ballygunge",
    "site_5989": "Botanical Garden",
    "site_6009": "Dasnagar",
}

BAND_DISCLAIMER = "Indicative band only; this is not an official AQI or an AQI forecast."
EVALUATION_NOTE = (
    "Replay demo only: the production models were trained on data that includes these hours, "
    "so agreement with what happened is not evidence of accuracy."
)


def _clean_value(val: Any) -> Any:
    """Convert numpy/pandas values to plain Python types and NaN/Inf to None."""
    if val is None:
        return None
    if isinstance(val, dict):
        return {str(k): _clean_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_clean_value(v) for v in val]
    if isinstance(val, pd.Timestamp):
        return None if pd.isna(val) else val.isoformat()
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        return None if (math.isnan(fval) or math.isinf(fval)) else fval
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    return val


def _data_root() -> Path:
    env_root = os.environ.get("AIRSENSE_DATA_ROOT")
    if env_root:
        return Path(env_root)
    return Path(__file__).parent / "local_data"


@asynccontextmanager
async def lifespan(app: FastAPI):
    if getattr(app.state, "data_root", None) is None:
        app.state.data_root = _data_root()
    root = Path(app.state.data_root)
    if getattr(app.state, "wide", None) is None:
        app.state.wide = infer.load_wide(root)
    if getattr(app.state, "models", None) is None or getattr(app.state, "manifest", None) is None:
        models, manifest = infer.load_models(root / "data" / "models_v2_prod")
        app.state.models = models
        app.state.manifest = manifest
    yield


app = FastAPI(
    title="AirSense Replay API",
    description="Replay-mode PM2.5/PM10 forecasting API for Kolkata and Howrah stations.",
    lifespan=lifespan,
)


def _parse_hour(value: str, wide: dict[str, pd.DataFrame]) -> pd.Timestamp:
    try:
        ts = pd.Timestamp(value)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Cannot parse timestamp '{value}': {exc}") from exc
    if pd.isna(ts):
        raise HTTPException(status_code=422, detail=f"Cannot parse timestamp '{value}'.")
    if ts.tzinfo is not None:
        raise HTTPException(status_code=422, detail=f"Timestamp '{value}' must not include a timezone.")
    if ts.minute != 0 or ts.second != 0 or ts.microsecond != 0 or ts.nanosecond != 0:
        raise HTTPException(status_code=422, detail=f"Timestamp '{value}' must be a whole hour (minute/second = 00).")

    idx = wide["PM2.5"].index
    data_start, data_end = idx.min(), idx.max()
    if ts < data_start or ts > data_end or ts not in idx:
        raise HTTPException(
            status_code=422,
            detail=f"Timestamp '{ts.isoformat()}' is outside the available data range ({data_start.isoformat()} to {data_end.isoformat()}).",
        )
    return ts


def _validate_station(station: Optional[str], wide: dict[str, pd.DataFrame]) -> Optional[str]:
    if station is None:
        return None
    if station not in STATIONS or station not in wide["PM2.5"].columns:
        raise HTTPException(status_code=404, detail=f"Unknown station '{station}'.")
    return station


@app.get("/health")
def health() -> dict[str, Any]:
    wide = app.state.wide
    models = app.state.models
    manifest = app.state.manifest
    idx = wide["PM2.5"].index
    return _clean_value(
        {
            "status": "ok",
            "mode": "replay",
            "data_start": idx.min(),
            "data_end": idx.max(),
            "trained_through": manifest.get("trained_through"),
            "models": len(models),
        }
    )


@app.get("/stations")
def stations() -> dict[str, Any]:
    return {"stations": [{"id": sid, "name": name} for sid, name in STATIONS.items()]}


@app.get("/forecast")
def get_forecast(
    origin: str = Query(..., description="Origin hour in YYYY-MM-DDTHH:00 format (no timezone)"),
    station: Optional[str] = Query(None, description="Optional station_id"),
) -> dict[str, Any]:
    wide = app.state.wide
    models = app.state.models
    manifest = app.state.manifest

    origin_ts = _parse_hour(origin, wide)
    _validate_station(station, wide)
    station_filter = [station] if station else None

    fc_df = infer.forecast(wide, models, manifest, origin_ts, stations=station_filter)
    fresh_df = infer.freshness(wide, origin_ts)
    if station is not None:
        fresh_df = fresh_df[fresh_df["station_id"] == station]

    forecasts_out = []
    for row in fc_df.itertuples(index=False):
        band = aqi.indicative_band(row.pollutant, row.forecast)
        forecasts_out.append(
            {
                "station_id": row.station_id,
                "pollutant": row.pollutant,
                "horizon_h": row.horizon_h,
                "origin": row.origin,
                "target_time": row.target_time,
                "forecast": row.forecast,
                "persistence": row.persistence,
                "seasonal_naive": row.seasonal_naive,
                "indicative_band": band,
            }
        )

    freshness_out = fresh_df.to_dict(orient="records")
    return _clean_value(
        {
            "mode": "replay",
            "origin": origin_ts,
            "band_disclaimer": BAND_DISCLAIMER,
            "evaluation_note": EVALUATION_NOTE,
            "forecasts": forecasts_out,
            "freshness": freshness_out,
        }
    )


@app.get("/aqi")
def get_aqi(
    station: str = Query(..., description="Station ID"),
    at: str = Query(..., description="Observation hour in YYYY-MM-DDTHH:00 format (no timezone)"),
) -> dict[str, Any]:
    wide = app.state.wide
    _validate_station(station, wide)
    at_ts = _parse_hour(at, wide)
    result = aqi.observed_aqi(wide, station, at_ts)
    return _clean_value({"mode": "replay", **result})


@app.post("/alerts")
def post_alerts(
    origin: str = Query(..., description="Origin hour in YYYY-MM-DDTHH:00 format (no timezone)"),
    station: Optional[str] = Query(None, description="Optional station_id"),
) -> dict[str, Any]:
    wide = app.state.wide
    models = app.state.models
    manifest = app.state.manifest
    data_root = Path(app.state.data_root)

    origin_ts = _parse_hour(origin, wide)
    _validate_station(station, wide)
    station_filter = [station] if station else None

    fc_df = infer.forecast(wide, models, manifest, origin_ts, stations=station_filter)
    fresh_df = infer.freshness(wide, origin_ts)

    if fc_df.empty:
        decisions_out: list[dict[str, Any]] = []
    else:
        log_path = data_root / "logs" / "alerts_replay.csv"
        decisions_df = alerts.evaluate(fc_df, fresh_df, log_path=log_path, now=origin_ts)
        decisions_out = decisions_df.to_dict(orient="records")

    return _clean_value(
        {
            "mode": "replay",
            "origin": origin_ts,
            "band_disclaimer": BAND_DISCLAIMER,
            "evaluation_note": EVALUATION_NOTE,
            "decisions": decisions_out,
        }
    )
