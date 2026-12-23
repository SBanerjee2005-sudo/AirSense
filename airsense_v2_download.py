"""Version 2 data download: PM, weather and gases for the 11 stations, month by month.
Writes only to data/raw_v2 and never overwrites a file. Does not touch the v1 master.
Usage in Colab (key typed with getpass in the notebook, never saved):
    import airsense_v2_download as dl
    dl.main(API_KEY)
"""
import hashlib
import time
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

ROOT = Path("/content/drive/MyDrive/AirSense")
URL = "https://airquality.xkdr.org/v1/measurements"
MONTHS = pd.period_range("2024-10", "2026-11", freq="M")
GROUPS = {
    "pm": ["PM2.5", "PM10"],
    "met": ["AT", "RH", "WS", "WD", "RF", "BP", "SR", "NO2", "CO", "SO2", "Ozone"],
}
COLUMNS = {"station_id", "parameter_name", "unit", "collected_at", "value"}


def build_params(stations, parameters, month):
    return ([("station", s) for s in stations] + [("parameter", p) for p in parameters]
            + [("start", str(month.start_time.date())), ("end", str(month.end_time.date())),
               ("agg", "raw"), ("format", "csv")])


def download_month(api_key, stations, month, group, out_dir, get=requests.get, tries=3):
    path = out_dir / f"measurements_{month.year}_{month.month:02d}_{group}.csv"
    if path.exists():
        return {"file": path.name, "status": "kept existing file"}
    params = build_params(stations, GROUPS[group], month)
    for attempt in range(1, tries + 1):
        try:
            r = get(URL, headers={"Authorization": f"Bearer {api_key}"}, params=params, timeout=90)
            r.raise_for_status()
            break
        except Exception as error:
            if attempt == tries:
                raise
            print(f"  retry {attempt} for {path.name}: {error}")
            time.sleep(5 * attempt)
    assert r.headers.get("X-Truncated", "false").lower() == "false", f"{path.name}: truncated"
    df = pd.read_csv(StringIO(r.text))
    reported = r.headers.get("X-Row-Count")
    if reported is not None:
        assert len(df) == int(reported), f"{path.name}: {len(df)} rows, API reported {reported}"
    if len(df):
        assert COLUMNS <= set(df.columns), f"{path.name}: unexpected columns {list(df.columns)}"
        keys = ["station_id", "parameter_name", "collected_at"]
        assert not df.duplicated(keys).any(), f"{path.name}: duplicate keys"
        assert set(df["parameter_name"]) <= set(GROUPS[group]), f"{path.name}: unexpected parameters"
    path.write_text(r.text, encoding="utf-8")
    return {"file": path.name, "status": "downloaded", "rows": len(df),
            "stations": df["station_id"].nunique() if len(df) else 0,
            "first": df["collected_at"].min() if len(df) else None,
            "last": df["collected_at"].max() if len(df) else None,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main(api_key, root=ROOT, get=requests.get):
    stations = pd.read_csv(root / "data/raw/selected_stations_latest.csv")["station_id"].dropna().unique().tolist()
    assert len(stations) == 11, "Expected 11 stations"
    out_dir = root / "data/raw_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = []
    for month in MONTHS:
        for group in GROUPS:
            info = download_month(api_key, stations, month, group, out_dir, get=get)
            print(f"{month} {group}: {info['status']} {info.get('rows', '')}")
            log.append(info)
    manifest = out_dir / "download_manifest.csv"
    pd.DataFrame(log).to_csv(manifest, index=False)
    print("\nFinished. Manifest:", manifest)


if __name__ == "__main__":
    raise SystemExit("Run from a notebook cell: import airsense_v2_download as dl; dl.main(API_KEY)")
