"""Alert rules for forecasts.

An alert is raised only if: the forecast maps to the Poor band or worse (indicative, from the hourly
forecast against CPCB 24-hour breakpoints); the station's data is fresh; and the same station,
pollutant and category has not already alerted within the cooldown. Every decision is logged.
"""
from pathlib import Path

import pandas as pd

import airsense_v2_aqi as aqi

ALERT_FROM_INDEX = 201  # start of the Poor band
COOLDOWN_HOURS = 6
LOG_COLUMNS = ["logged_at", "origin", "target_time", "station_id", "pollutant", "horizon_h", "forecast",
               "indicative_index", "indicative_category", "decision", "reason"]


def evaluate(forecasts, freshness, log_path, now, cooldown_hours=COOLDOWN_HOURS):
    now = pd.Timestamp(now)
    log_path = Path(log_path)
    history = pd.read_csv(log_path, parse_dates=["logged_at"]) if log_path.exists() else pd.DataFrame(columns=LOG_COLUMNS)
    sent = history[history["decision"] == "alert"]
    stale = set(freshness.loc[freshness["stale"], "station_id"])
    rows = []
    for r in forecasts.itertuples():
        band = aqi.indicative_band(r.pollutant, r.forecast)
        if band is None:
            continue
        decision, reason = "no_alert", "below the alert level"
        if band["indicative_index"] >= ALERT_FROM_INDEX:
            if r.station_id in stale:
                decision, reason = "suppressed", "station data is stale"
            else:
                recent = sent[(sent["station_id"] == r.station_id) & (sent["pollutant"] == r.pollutant)
                              & (sent["indicative_category"] == band["indicative_category"])
                              & (sent["logged_at"] > now - pd.Timedelta(hours=cooldown_hours))
                              & (sent["logged_at"] <= now)]
                if len(recent):
                    decision, reason = "suppressed", f"same alert already sent within {cooldown_hours} h"
                else:
                    decision, reason = "alert", "indicative band is Poor or worse"
        rows.append({"logged_at": now, "origin": r.origin, "target_time": r.target_time,
                     "station_id": r.station_id, "pollutant": r.pollutant, "horizon_h": r.horizon_h,
                     "forecast": round(r.forecast, 1), "indicative_index": band["indicative_index"],
                     "indicative_category": band["indicative_category"], "decision": decision, "reason": reason})
        # a sent alert counts immediately, so repeated rows in one run are also de-duplicated
        if decision == "alert":
            sent = pd.concat([sent, pd.DataFrame([rows[-1]])], ignore_index=True)
    result = pd.DataFrame(rows, columns=LOG_COLUMNS)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([history, result], ignore_index=True).to_csv(log_path, index=False)
    return result
