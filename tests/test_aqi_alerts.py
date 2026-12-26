import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import airsense_v2_alerts as alerts
import airsense_v2_aqi as aqi


def test_official_worked_examples():
    assert aqi.sub_index("PM2.5", 150)[0] == 323   # worked example in the CPCB description
    assert aqi.sub_index("PM2.5", 45)[0] == 75     # worked example in the CPCB description
    assert aqi.sub_index("PM2.5", 31)[0] == 51
    assert aqi.sub_index("PM2.5", 60)[0] == 100


@pytest.mark.parametrize("pollutant,value,expected", [
    ("PM2.5", 30, "Good"), ("PM2.5", 61, "Moderately polluted"), ("PM2.5", 100, "Poor"),
    ("PM2.5", 200, "Very poor"), ("PM2.5", 300, "Severe"),
    ("PM10", 50, "Good"), ("PM10", 120, "Moderately polluted"), ("PM10", 300, "Poor"), ("PM10", 400, "Very poor"),
    ("NO2", 100, "Moderately polluted"), ("CO", 3.0, "Moderately polluted"), ("Ozone", 120, "Moderately polluted")])
def test_categories(pollutant, value, expected):
    assert aqi.sub_index(pollutant, value)[1] == expected


def test_severe_is_flagged_and_capped():
    index, name, extrapolated = aqi.sub_index("PM2.5", 5000)
    assert index == 500 and name == "Severe" and extrapolated


def test_missing_value_gives_none():
    assert aqi.sub_index("PM10", float("nan")) is None


def make_wide(hours=30, missing_pm25=0):
    idx = pd.date_range("2025-03-01", periods=hours, freq="h")
    wide = {p: pd.DataFrame({"s1": np.full(hours, v)}, index=idx)
            for p, v in (("PM2.5", 45.0), ("PM10", 60.0), ("NO2", 30.0), ("SO2", 10.0), ("CO", 0.8), ("Ozone", 40.0))}
    if missing_pm25:
        wide["PM2.5"].iloc[-missing_pm25:, 0] = np.nan
    return wide, idx[-1]


def test_observed_aqi_takes_the_worst_sub_index():
    wide, at = make_wide()
    result = aqi.observed_aqi(wide, "s1", at)
    assert result["aqi"] == 75 and result["dominant_pollutant"] == "PM2.5" and result["category"] == "Satisfactory"


def test_pollutant_with_less_than_16_hours_is_left_out():
    wide, at = make_wide(missing_pm25=12)  # only 12 of the last 24 hours remain
    result = aqi.observed_aqi(wide, "s1", at)
    assert "PM2.5" not in result["sub_indices"] and result["dominant_pollutant"] == "PM10"


def test_needs_three_pollutants_including_a_particle():
    wide, at = make_wide()
    only_gases = {k: wide[k] for k in ("NO2", "SO2", "CO")}
    assert aqi.observed_aqi(only_gases, "s1", at)["aqi"] is None
    two = {k: wide[k] for k in ("PM2.5", "NO2")}
    assert aqi.observed_aqi(two, "s1", at)["aqi"] is None


def forecasts(value, station="s1"):
    origin = pd.Timestamp("2025-03-01 12:00")
    return pd.DataFrame([{"station_id": station, "pollutant": "PM2.5", "horizon_h": 6, "origin": origin,
                          "target_time": origin + pd.Timedelta(hours=6), "forecast": value,
                          "persistence": value, "seasonal_naive": value}])


def fresh(stale=False):
    return pd.DataFrame([{"station_id": "s1", "hours_since_last_pm25": 20.0 if stale else 1.0, "stale": stale}])


def test_alert_fires_logs_and_is_suppressed_by_cooldown(tmp_path):
    log, now = tmp_path / "alerts.csv", pd.Timestamp("2025-03-01 12:00")
    first = alerts.evaluate(forecasts(130), fresh(), log, now)
    assert first["decision"].tolist() == ["alert"]
    again = alerts.evaluate(forecasts(130), fresh(), log, now + pd.Timedelta(hours=2))
    assert again["decision"].tolist() == ["suppressed"] and "already sent" in again["reason"].iloc[0]
    later = alerts.evaluate(forecasts(130), fresh(), log, now + pd.Timedelta(hours=8))
    assert later["decision"].tolist() == ["alert"]
    assert len(pd.read_csv(log)) == 3


def test_no_alert_below_threshold_and_stale_station_is_suppressed(tmp_path):
    log, now = tmp_path / "alerts.csv", pd.Timestamp("2025-03-01 12:00")
    assert alerts.evaluate(forecasts(50), fresh(), log, now)["decision"].tolist() == ["no_alert"]
    stale = alerts.evaluate(forecasts(130), fresh(stale=True), log, now)
    assert stale["decision"].tolist() == ["suppressed"] and "stale" in stale["reason"].iloc[0]


def test_later_replay_alert_does_not_suppress_an_earlier_hour(tmp_path):
    log = tmp_path / "alerts.csv"
    alerts.evaluate(forecasts(130), fresh(), log, pd.Timestamp("2025-03-10 12:00"))
    earlier = alerts.evaluate(forecasts(130), fresh(), log, pd.Timestamp("2025-03-01 12:00"))
    assert earlier["decision"].tolist() == ["alert"]
