"""CPCB National AQI sub-index and AQI from observed data, and indicative bands for forecasts.

Breakpoints and rules follow the CPCB National AQI (launched 2014), as published in the
"National Air Quality Index" entry of the Indian Economic Service Arthapedia:
  * sub-index is linear within each category;
  * 24-hour averages for PM10, PM2.5, NO2, SO2; 8-hour for CO (mg/m3) and O3;
  * at least 16 hours of data are needed for a 24-hour sub-index;
  * overall AQI needs at least 3 pollutants, one of them PM2.5 or PM10; it is the worst sub-index.
Assumptions that the source does not spell out (documented here, not hidden):
  * CO and O3 use the highest 8-hour running mean in the last 24 hours, with at least 6 valid
    hours in an 8-hour window;
  * in the Severe band, where no upper limit is given, the sub-index is extrapolated with the slope of
    the Very Poor band and capped at 500.
"""
import numpy as np
import pandas as pd

CATEGORIES = [(0, 50, "Good"), (51, 100, "Satisfactory"), (101, 200, "Moderately polluted"),
              (201, 300, "Poor"), (301, 400, "Very poor"), (401, 500, "Severe")]

# (conc_low, conc_high, aqi_low, aqi_high); high is None for the open-ended Severe band
BREAKPOINTS = {
    "PM10": [(0, 50, 0, 50), (51, 100, 51, 100), (101, 250, 101, 200), (251, 350, 201, 300),
             (351, 430, 301, 400), (431, None, 401, 500)],
    "PM2.5": [(0, 30, 0, 50), (31, 60, 51, 100), (61, 90, 101, 200), (91, 120, 201, 300),
              (121, 250, 301, 400), (251, None, 401, 500)],
    "NO2": [(0, 40, 0, 50), (41, 80, 51, 100), (81, 180, 101, 200), (181, 280, 201, 300),
            (281, 400, 301, 400), (401, None, 401, 500)],
    "SO2": [(0, 40, 0, 50), (41, 80, 51, 100), (81, 380, 101, 200), (381, 800, 201, 300),
            (801, 1600, 301, 400), (1601, None, 401, 500)],
    "Ozone": [(0, 50, 0, 50), (51, 100, 51, 100), (101, 168, 101, 200), (169, 208, 201, 300),
              (209, 748, 301, 400), (749, None, 401, 500)],
    "CO": [(0, 1.0, 0, 50), (1.1, 2.0, 51, 100), (2.1, 10, 101, 200), (10, 17, 201, 300),
           (17, 34, 301, 400), (34, None, 401, 500)],
}
DAILY = ("PM2.5", "PM10", "NO2", "SO2")
EIGHT_HOUR = ("CO", "Ozone")
MIN_DAILY_HOURS = 16
MIN_8H_WINDOW_HOURS = 6


def category(index):
    for low, high, name in CATEGORIES:
        if index <= high:
            return name
    return "Severe"


def sub_index(pollutant, concentration):
    """Return (sub-index, category, extrapolated). None if the concentration is missing."""
    if concentration is None or np.isnan(concentration):
        return None
    bands = BREAKPOINTS[pollutant]
    for position, (c_lo, c_hi, i_lo, i_hi) in enumerate(bands):
        if c_hi is None:  # Severe: extend the Very Poor slope, cap at 500
            p_lo, p_hi, q_lo, q_hi = bands[position - 1]
            slope = (q_hi - q_lo) / (p_hi - p_lo)
            value = min(500.0, i_lo + (concentration - c_lo) * slope)
            return int(round(value)), "Severe", True
        if concentration <= c_hi:
            value = i_lo + max(concentration - c_lo, 0.0) * (i_hi - i_lo) / (c_hi - c_lo)
            index = int(round(value))
            return index, category(index), False


def observed_aqi(wide, station, at):
    """CPCB-style AQI at time `at` from hourly data, using only observations up to `at`."""
    at = pd.Timestamp(at)
    window = at - pd.Timedelta(hours=23)
    subs = {}
    for pollutant in DAILY + EIGHT_HOUR:
        if pollutant not in wide:
            continue
        hours = wide[pollutant][station].loc[window:at]
        if pollutant in DAILY:
            if hours.notna().sum() < MIN_DAILY_HOURS:
                continue
            concentration = hours.mean()
        else:
            means = hours.rolling(8, min_periods=MIN_8H_WINDOW_HOURS).mean().dropna()
            if means.empty:
                continue
            concentration = means.max()
        result = sub_index(pollutant, concentration)
        if result is not None:
            subs[pollutant] = result
    enough = len(subs) >= 3 and ("PM2.5" in subs or "PM10" in subs)
    out = {"station_id": station, "time": at, "sub_indices": {k: v[0] for k, v in subs.items()},
           "aqi": None, "category": None, "dominant_pollutant": None, "note": ""}
    if enough:
        dominant = max(subs, key=lambda k: subs[k][0])
        out.update(aqi=subs[dominant][0], category=subs[dominant][1], dominant_pollutant=dominant)
    else:
        out["note"] = "Insufficient data: need 3 pollutants including PM2.5 or PM10"
    return out


def indicative_band(pollutant, hourly_value):
    """Map an hourly forecast to the CPCB 24-hour breakpoints. NOT an official AQI."""
    result = sub_index(pollutant, hourly_value)
    return None if result is None else {"indicative_index": result[0], "indicative_category": result[1]}
