import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import airsense_replay_page as page


def test_first_week_cannot_be_chosen():
    index = pd.date_range("2024-10-01", "2024-10-31 23:00", freq="h")
    first, last = page.origin_limits(index)
    assert first == pd.Timestamp("2024-10-08 00:00") and last == index.max()


def test_table_compares_with_the_target_hour_and_leaves_missing_values_empty():
    index = pd.date_range("2025-03-01", periods=48, freq="h")
    wide = {"PM2.5": pd.DataFrame({"s1": np.arange(48.0)}, index=index)}
    origin = index[30]
    forecasts = pd.DataFrame([
        {"station_id": "s1", "pollutant": "PM2.5", "horizon_h": h, "origin": origin,
         "target_time": origin + pd.Timedelta(hours=h), "forecast": 40.0, "persistence": 30.0,
         "seasonal_naive": 20.0} for h in (6, 24)])
    table = page.build_table(forecasts, wide, "s1")
    assert table["Observed later"].iloc[0] == 36.0
    assert table["Forecast minus observed"].iloc[0] == 4.0
    assert np.isnan(table["Observed later"].iloc[1])  # 24 h ahead is past the end of the data
