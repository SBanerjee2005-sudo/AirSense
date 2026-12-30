import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import airsense_map_page as page

AT = pd.Timestamp("2026-05-01 18:00")


def make(values):
    """values: station id -> (forecast, low, high) for PM2.5."""
    forecasts = pd.DataFrame([{"station_id": s, "forecast": f, "low": lo, "high": hi, "target_time": AT}
                              for s, (f, lo, hi) in values.items()])
    wide = {"PM2.5": pd.DataFrame({s: [50.0] for s in page.STATIONS}, index=[AT])}
    return page.station_table(forecasts, wide, "PM2.5")


def test_every_station_is_listed_and_outlooks_are_separated():
    table = make({"site_1416": (130, 90, 170), "site_296": (70, 40, 130), "site_309": (20, 10, 40)})
    assert len(table) == len(page.STATIONS)
    outlook = table.set_index("station_id")["Outlook"]
    assert outlook["site_1416"] == page.EXPECTED
    assert outlook["site_296"] == page.POSSIBLE
    assert outlook["site_309"] == page.BELOW
    assert outlook["site_5101"] == page.NO_FORECAST


def test_headline_counts_only_stations_with_a_forecast():
    level, text = page.headline(make({"site_1416": (130, 90, 170), "site_296": (70, 40, 130)}), "PM2.5", 6)
    assert level == "error" and "1 of 2 stations" in text and "1 more" in text
    assert page.headline(make({"site_296": (70, 40, 130)}), "PM2.5", 6)[0] == "warning"
    assert page.headline(make({"site_309": (20, 10, 40)}), "PM2.5", 6)[0] == "success"
