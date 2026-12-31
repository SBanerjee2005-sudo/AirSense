"""Dashboard page: forecast from a past hour (replay mode), then compare with what happened."""
import os
import tempfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import airsense_v2_alerts as alerts
import airsense_v2_aqi as aqi
import airsense_v2_explain as why
import airsense_v2_infer as infer
import airsense_v2_ranges as ranges
from airsense_api import BAND_DISCLAIMER, EVALUATION_NOTE, STATIONS

SKIP_DAYS = 7  # the models use up to a week of history
DEFAULT_ORIGIN = pd.Timestamp("2026-11-01 12:00")


def data_root() -> Path:
    env = os.environ.get("AIRSENSE_DATA_ROOT")
    return Path(env) if env else Path(__file__).parent / "local_data"


@st.cache_resource(show_spinner="Loading data and models...")
def load_everything(root: str):
    wide = infer.load_wide(Path(root))
    models, manifest = infer.load_models(Path(root) / "data" / "models_v2_prod")
    return wide, models, manifest


@st.cache_resource(show_spinner="Loading range models...")
def load_range_models(folder: str):
    return ranges.load_ranges(folder)


def range_record(folder: Path) -> str:
    """How often the ranges held in the later check, read from the saved table."""
    path = folder / "later_check_by_target.csv"
    if not path.exists():
        return ""
    t = pd.read_csv(path)
    return (f" In a later check (April to 8 November 2026) the real value fell inside "
            f"{t['coverage_%'].min():.0f}% to {t['coverage_%'].max():.0f}% of the time, but only "
            f"{t['coverage_top10_%'].min():.0f}% to {t['coverage_top10_%'].max():.0f}% "
            f"in the most polluted 10% of hours.")


def origin_limits(index: pd.DatetimeIndex) -> tuple[pd.Timestamp, pd.Timestamp]:
    return index.min() + pd.Timedelta(days=SKIP_DAYS), index.max()


def build_table(forecasts: pd.DataFrame, wide: dict, station: str) -> pd.DataFrame:
    """One row per forecast, with the value observed at the target hour (empty if there is none)."""
    rows = []
    for r in forecasts.itertuples():
        series = wide[r.pollutant][station]
        actual = series.get(r.target_time, float("nan"))
        band = aqi.indicative_band(r.pollutant, r.forecast)
        extra = {"Likely low": r.low, "Likely high": r.high} if "low" in forecasts.columns else {}
        rows.append({
            "Pollutant": r.pollutant,
            "Hours ahead": int(r.horizon_h),
            "Target time": r.target_time,
            "Forecast": r.forecast,
            **extra,
            "Last reading": r.persistence,
            "Day before target": r.seasonal_naive,
            "Indicative band": band["indicative_category"] if band else None,
            "Observed later": actual,
            "Forecast minus observed": r.forecast - actual,
        })
    return pd.DataFrame(rows)


def history_chart(table: pd.DataFrame, wide: dict, station: str, pollutant: str, origin: pd.Timestamp):
    series = wide[pollutant][station]
    before = series.loc[origin - pd.Timedelta(hours=72):origin]
    after = series.loc[origin:origin + pd.Timedelta(hours=24)]
    points = table[table["Pollutant"] == pollutant]
    fig = go.Figure()
    fig.add_scatter(x=before.index, y=before.values, name="Observed before", line=dict(color="#2563eb"))
    fig.add_scatter(x=after.index, y=after.values, name="Observed later", line=dict(color="#94a3b8", dash="dot"))
    if "Likely low" in points.columns:
        # one vertical bar per forecast, from the low to the high end of the range
        for i, r in enumerate(points.to_dict("records")):
            fig.add_scatter(x=[r["Target time"]] * 2, y=[r["Likely low"], r["Likely high"]], mode="lines",
                            line=dict(color="rgba(249,115,22,0.35)", width=10),
                            name="80% range", legendgroup="range", showlegend=i == 0)
    fig.add_scatter(x=points["Target time"], y=points["Forecast"], name="Forecast", mode="markers",
                    marker=dict(color="#f97316", size=12, symbol="diamond"))
    fig.update_layout(yaxis_title=f"{pollutant} (µg/m³)", xaxis_title=None)
    return fig


def why_chart(result: dict):
    labels = ["Model's typical change"] + list(result["pushes"])
    values = [result["typical_change"]] + list(result["pushes"].values())
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", text=[f"{v:+.1f}" for v in values], textposition="auto",
        marker_color=["#f97316" if v > 0 else "#2563eb" for v in values]))
    fig.update_layout(xaxis_title="Push on the forecast change (µg/m³)", yaxis=dict(autorange="reversed"),
                      height=360, margin=dict(l=0, r=0, t=10, b=0))
    return fig


def render_why(wide, models, manifest, forecasts, station, origin) -> None:
    st.subheader("Why this forecast?")
    choices = [(r.pollutant, int(r.horizon_h)) for r in forecasts.itertuples()]
    pollutant, horizon = st.selectbox("Explain", choices, format_func=lambda c: f"{c[0]}, {c[1]} hours ahead")
    result = why.explain(wide, models, manifest, station, pollutant, horizon, origin)
    st.markdown(why.sentence(result, pollutant, horizon))
    st.plotly_chart(why_chart(result), width="stretch")
    st.caption("Orange pushes the forecast up, blue pushes it down. The bars add up to the predicted change. "
               "They show what the model relied on, not what causes pollution.")


def render_replay() -> None:
    st.title("Forecast now (replay mode)")
    st.caption("Pick a past hour. The forecast uses only readings up to that hour. This is not a live forecast.")
    st.warning(EVALUATION_NOTE)

    root = data_root()
    if not (root / "data" / "processed_v2" / "airsense_v2_master_hourly.csv").exists() \
            or not (root / "data" / "models_v2_prod" / "manifest.json").exists():
        st.error(f"Data or models not found in `{root}`. Copy `data/processed_v2` and `data/models_v2_prod` there.")
        return
    wide, models, manifest = load_everything(str(root))
    index = wide["PM2.5"].index
    first, last = origin_limits(index)
    default = min(max(DEFAULT_ORIGIN, first), last)

    c1, c2, c3 = st.columns(3)
    station = c1.selectbox("Station", list(STATIONS), format_func=STATIONS.get)
    day = c2.date_input("Date", value=default.date(), min_value=first.date(), max_value=last.date())
    hour = c3.selectbox("Hour", range(24), index=default.hour, format_func=lambda h: f"{h:02d}:00")
    origin = pd.Timestamp(day) + pd.Timedelta(hours=hour)
    if origin < first or origin > last or origin not in index:
        st.info(f"Choose an hour between {first:%d %b %Y %H:%M} and {last:%d %b %Y %H:%M}.")
        return

    fresh = infer.freshness(wide, origin)
    mine = fresh[fresh["station_id"] == station].iloc[0]
    observed = aqi.observed_aqi(wide, station, origin)
    m1, m2 = st.columns(2)
    age = mine["hours_since_last_pm25"]
    m1.metric("Hours since last PM2.5 reading", "No reading" if age == float("inf") else f"{age:.0f}")
    m2.metric("AQI from observed data", "Not enough data" if observed["aqi"] is None
              else f"{observed['aqi']} ({observed['category']})")
    if bool(mine["stale"]):
        st.error("This station's data is stale, so alerts for it are suppressed.")

    forecasts = infer.forecast(wide, models, manifest, origin, stations=[station])
    if forecasts.empty:
        st.info("No forecast: this station has no PM reading at the chosen hour. Try another hour.")
        return
    range_folder = root / "data" / "intervals_v2"
    range_models = load_range_models(str(range_folder))
    if range_models:
        forecasts = ranges.add_ranges(wide, range_models, forecasts)
    table = build_table(forecasts, wide, station)
    missing = [p for p in ("PM2.5", "PM10") if p not in set(table["Pollutant"])]
    if missing:
        st.info(f"No {', '.join(missing)} forecast: there is no reading at the chosen hour.")

    if range_models:
        r = forecasts.sort_values(["pollutant", "horizon_h"], ascending=[False, True]).iloc[0]
        st.info(f"**In {r['horizon_h']} hours, {r['pollutant']} is likely to be between "
                f"{r['low']:.0f} and {r['high']:.0f} µg/m³** (80% range).")

    st.subheader("Forecasts (µg/m³)")
    number = st.column_config.NumberColumn(format="%.1f")
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        name: number for name in ("Forecast", "Last reading", "Day before target",
                                  "Observed later", "Forecast minus observed",
                                  "Likely low", "Likely high")})
    st.caption(BAND_DISCLAIMER + " An empty observed value means there is no reading for that hour.")

    if range_models:
        note = "The likely range is built to hold the real value about 8 times in 10." + range_record(range_folder)
        if origin <= pd.Timestamp("2026-03-31 23:00"):
            note += " The range models were trained or adjusted on data from this period, so judge them after March 2026."
        if ((forecasts["forecast"] < forecasts["low"]) | (forecasts["forecast"] > forecasts["high"])).any():
            note += " A forecast can fall outside its range because the two come from separately trained models."
        st.caption(note)

    pollutant = st.radio("Chart", sorted(set(table["Pollutant"]), reverse=True), horizontal=True)
    st.plotly_chart(history_chart(table, wide, station, pollutant, origin), width="stretch")

    render_why(wide, models, manifest, forecasts, station, origin)

    st.subheader("Alerts for this hour")
    # A throwaway log: the screen reruns on every click and must not change the real alert log.
    with tempfile.TemporaryDirectory() as folder:
        decisions = alerts.evaluate(forecasts, fresh, Path(folder) / "log.csv", now=origin)
    raised = decisions[decisions["decision"] != "no_alert"]
    if raised.empty:
        st.success("No forecast for this station reaches the Poor band at this hour.")
    else:
        st.dataframe(raised[["pollutant", "horizon_h", "target_time", "forecast",
                             "indicative_category", "decision", "reason"]], hide_index=True, width="stretch")
    st.caption("Alerts here are checked for this hour alone. Earlier alerts are not counted.")
