"""Dashboard page: all stations on a map for one past hour (replay mode)."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import airsense_v2_alerts as alerts
import airsense_v2_aqi as aqi
import airsense_v2_infer as infer
import airsense_v2_ranges as ranges
from airsense_api import BAND_DISCLAIMER, EVALUATION_NOTE, STATIONS
from airsense_replay_page import (DEFAULT_ORIGIN, data_root, load_everything, load_range_models,
                                  origin_limits, range_record)

STATION_FILE = Path(__file__).parent / "results_v2" / "selected_stations_latest.csv"
NO_FORECAST = "No forecast"
COLOURS = {"Good": "#1a9850", "Satisfactory": "#91cf60", "Moderately polluted": "#f2c200",
           "Poor": "#f97316", "Very poor": "#dc2626", "Severe": "#7f1d1d", NO_FORECAST: "#9ca3af"}
EXPECTED, POSSIBLE, BELOW = "Expected", "Possible", "Not expected"


def reaches_poor(pollutant: str, value: float) -> bool:
    band = aqi.indicative_band(pollutant, value)
    return band is not None and band["indicative_index"] >= alerts.ALERT_FROM_INDEX


def station_table(forecasts: pd.DataFrame, wide: dict, pollutant: str) -> pd.DataFrame:
    """One row for every station, including those without a forecast."""
    by_station = {r["station_id"]: r for r in forecasts.to_dict("records")}
    rows = []
    for station, name in STATIONS.items():
        r = by_station.get(station)
        if r is None:
            rows.append({"station_id": station, "Station": name, "Outlook": NO_FORECAST, "Band": NO_FORECAST})
            continue
        row = {"station_id": station, "Station": name, "Forecast": r["forecast"],
               "Band": aqi.indicative_band(pollutant, r["forecast"])["indicative_category"]}
        if "high" in r:
            row["Likely low"], row["Likely high"] = r["low"], r["high"]
        if reaches_poor(pollutant, r["forecast"]):
            row["Outlook"] = EXPECTED
        elif "high" in r and reaches_poor(pollutant, r["high"]):
            row["Outlook"] = POSSIBLE
        else:
            row["Outlook"] = BELOW
        row["Observed later"] = wide[pollutant][station].get(r["target_time"], float("nan"))
        rows.append(row)
    return pd.DataFrame(rows)


def headline(table: pd.DataFrame, pollutant: str, horizon: int) -> tuple[str, str]:
    """(level, sentence) for the banner. Level is error, warning, success or info."""
    have = table[table["Outlook"] != NO_FORECAST]
    if have.empty:
        return "info", "No station has a forecast for this hour. Try another hour."
    expected = int((have["Outlook"] == EXPECTED).sum())
    possible = int((have["Outlook"] == POSSIBLE).sum())
    start = f"In {horizon} hours, {pollutant}"
    if expected:
        extra = f" It is possible at {possible} more." if possible else ""
        return "error", f"{start} is expected to be Poor or worse at {expected} of {len(have)} stations.{extra}"
    if possible:
        return "warning", f"{start} could reach Poor or worse at {possible} of {len(have)} stations."
    return "success", f"{start} is not expected to reach Poor at any of {len(have)} stations."


def station_map(table: pd.DataFrame, places: pd.DataFrame):
    data = table.merge(places[["station_id", "latitude", "longitude"]], on="station_id")
    data["size"] = 1
    hover = {c: ":.0f" for c in ("Forecast", "Likely low", "Likely high") if c in data.columns}
    hover.update({"Outlook": True, "Band": False, "size": False, "latitude": False, "longitude": False})
    fig = px.scatter_map(data, lat="latitude", lon="longitude", color="Band", size="size", size_max=16,
                         hover_name="Station", hover_data=hover, color_discrete_map=COLOURS,
                         category_orders={"Band": list(COLOURS)}, map_style="carto-positron", zoom=10.4,
                         center={"lat": data["latitude"].mean(), "lon": data["longitude"].mean()}, height=520)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend_title_text="Forecast band")
    return fig


def render_map() -> None:
    st.title("City map (replay mode)")
    st.caption("All stations for one past hour. This is not a live forecast.")

    root = data_root()
    if not (root / "data" / "models_v2_prod" / "manifest.json").exists() or not STATION_FILE.exists():
        st.error("This page needs the local models and `results_v2/selected_stations_latest.csv`.")
        return
    wide, models, manifest = load_everything(str(root))
    index = wide["PM2.5"].index
    first, last = origin_limits(index)
    default = min(max(DEFAULT_ORIGIN, first), last)

    c1, c2, c3, c4 = st.columns(4)
    day = c1.date_input("Date", value=default.date(), min_value=first.date(), max_value=last.date(), key="map_day")
    hour = c2.selectbox("Hour", range(24), index=default.hour, format_func=lambda h: f"{h:02d}:00", key="map_hour")
    pollutant = c3.selectbox("Pollutant", ["PM2.5", "PM10"], key="map_pollutant")
    horizon = c4.selectbox("Hours ahead", [6, 12, 24], key="map_horizon")
    origin = pd.Timestamp(day) + pd.Timedelta(hours=hour)
    if origin < first or origin > last or origin not in index:
        st.info(f"Choose an hour between {first:%d %b %Y %H:%M} and {last:%d %b %Y %H:%M}.")
        return

    forecasts = infer.forecast(wide, models, manifest, origin)
    if not forecasts.empty:
        forecasts = forecasts[(forecasts["pollutant"] == pollutant) & (forecasts["horizon_h"] == horizon)]
    range_folder = root / "data" / "intervals_v2"
    range_models = load_range_models(str(range_folder))
    if range_models and not forecasts.empty:
        forecasts = ranges.add_ranges(wide, range_models, forecasts)

    table = station_table(forecasts, wide, pollutant)
    level, sentence = headline(table, pollutant, horizon)
    getattr(st, level)(f"**{sentence}**")
    st.plotly_chart(station_map(table, pd.read_csv(STATION_FILE)), width="stretch")

    shown = table.drop(columns="station_id")
    if "Forecast" in shown.columns:
        shown = shown.sort_values("Forecast", ascending=False, na_position="last")
    number = st.column_config.NumberColumn(format="%.0f")
    columns = {c: number for c in ("Forecast", "Likely low", "Likely high", "Observed later")}
    columns["Outlook"] = st.column_config.TextColumn("Poor or worse?")
    # tall enough to show every station without scrolling inside the table
    st.dataframe(shown, hide_index=True, width="stretch", height=35 * (len(shown) + 1) + 3, column_config=columns)

    note = BAND_DISCLAIMER + " \"Possible\" means only the top of the 80% range reaches Poor."
    if range_models:
        note += range_record(range_folder)
        if origin <= pd.Timestamp("2026-03-31 23:00"):
            note += " The range models used data from this period, so judge the ranges after March 2026."
    st.caption(note)
    st.warning(EVALUATION_NOTE)
