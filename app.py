from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AirSense — Kolkata & Howrah PM Forecasting",
    page_icon="🌫️",
    layout="wide",
)

RESULTS_V1_DIR = Path(__file__).parent / "results"
RESULTS_V2_DIR = Path(__file__).parent / "results_v2"

V1_CANDIDATE_META = {
    "C01": {"station": "Padmapukur", "pollutant": "PM10", "horizon": 6, "label": "C01 — Padmapukur PM10 (6h)"},
    "C02": {"station": "Victoria", "pollutant": "PM2.5", "horizon": 6, "label": "C02 — Victoria PM2.5 (6h)"},
    "C03": {"station": "Victoria", "pollutant": "PM10", "horizon": 12, "label": "C03 — Victoria PM10 (12h)"},
    "C04": {"station": "Victoria", "pollutant": "PM2.5", "horizon": 12, "label": "C04 — Victoria PM2.5 (12h)"},
    "C05": {"station": "Bidhannagar", "pollutant": "PM2.5", "horizon": 6, "label": "C05 — Bidhannagar PM2.5 (6h)"},
    "C06": {"station": "Bidhannagar", "pollutant": "PM2.5", "horizon": 12, "label": "C06 — Bidhannagar PM2.5 (12h)"},
}


# ---------------------------------------------------------------------------
# Data Loaders (read ONLY from results_v2/ and results/)
# ---------------------------------------------------------------------------
@st.cache_data
def load_v2_csv(filename: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS_V2_DIR / filename)


@st.cache_data
def load_v2_predictions() -> pd.DataFrame:
    cols = ["station_id", "pollutant", "horizon_h", "target_time", "actual", "pred", "persistence", "seasonal"]
    df = pd.read_csv(
        RESULTS_V2_DIR / "final_test_predictions.csv",
        usecols=cols,
        dtype={"station_id": "category", "pollutant": "category", "horizon_h": "int8"},
    )
    df["target_time"] = pd.to_datetime(df["target_time"])
    return df


@st.cache_data
def load_v1_csv(filename: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS_V1_DIR / filename)


@st.cache_data
def load_v1_forecasts() -> pd.DataFrame:
    df = pd.read_csv(RESULTS_V1_DIR / "final_test_forecasts.csv")
    df["target_time"] = pd.to_datetime(df["target_time"])
    horizons = df["candidate_id"].map(lambda c: V1_CANDIDATE_META[c]["horizon"])
    df["lead"] = df.groupby("candidate_id").cumcount() % horizons + 1
    return df


def enrich_v1_candidates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["station"] = out["candidate_id"].map(lambda c: V1_CANDIDATE_META[c]["station"])
    out["pollutant"] = out["candidate_id"].map(lambda c: V1_CANDIDATE_META[c]["pollutant"])
    out["horizon_h"] = out["candidate_id"].map(lambda c: V1_CANDIDATE_META[c]["horizon"])
    return out


def station_lookup() -> dict[str, str]:
    stations = load_v2_csv("selected_stations_latest.csv")
    return dict(zip(stations["station_id"], stations["station_name"]))


# ===========================================================================
# VERSION 2 PAGES
# ===========================================================================

# ---------------------------------------------------------------------------
# V2 Page 1: Overview (v2)
# ---------------------------------------------------------------------------
def render_v2_overview() -> None:
    st.title("AirSense v2: Final Test Overview")
    st.caption(
        "PM2.5 and PM10 forecasting across 11 stations in Kolkata and Howrah (6h, 12h, and 24h horizons). "
        "Test period: 2026-04-01 to 2026-11-08. Metrics read directly from `results_v2/final_test_summary.csv`."
    )

    summary = load_v2_csv("final_test_summary.csv")
    total_targets = int(summary["targets"].sum())
    total_beat = int(summary["beat_baseline"].sum())
    total_sig = int(summary["significant"].sum())

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Targets Beating Better Baseline", f"{total_beat} / {total_targets}")
        st.caption("All 66 station, pollutant, and horizon targets")
    with c2:
        st.metric("Statistically Significant Gains", f"{total_sig} / {total_targets}")
        st.caption("95% day-block bootstrap CI excludes zero")
    with c3:
        st.metric("Non-Significant Targets", f"{total_targets - total_sig} / {total_targets}")
        st.caption("Rabindra Sarobar 24h (PM2.5 & PM10)")

    st.success(
        f"**Headline Result (v2):** All **{total_beat} of {total_targets}** station, pollutant, and horizon "
        f"targets beat the better baseline (persistence or seasonal naive), and **{total_sig} of {total_targets}** "
        "did so with a 95% day-block bootstrap interval excluding zero."
    )

    st.subheader("Mean Skill (%) by Pollutant and Horizon")
    plot_df = summary.copy()
    plot_df["Horizon"] = plot_df["horizon_h"].astype(str) + "h"
    fig = px.bar(
        plot_df,
        x="Horizon",
        y="mean_skill_pct",
        color="pollutant",
        barmode="group",
        text="mean_skill_pct",
        title="Final Test Mean Skill (%) vs. Better Baseline",
        color_discrete_map={"PM2.5": "#2563eb", "PM10": "#0ea5e9"},
    )
    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig.update_layout(xaxis_title="Forecast Horizon", yaxis_title="Mean Skill (%)", legend_title="Pollutant")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Summary by Pollutant and Horizon")
    display_df = summary.rename(
        columns={
            "pollutant": "Pollutant",
            "horizon_h": "Horizon (h)",
            "targets": "Targets",
            "beat_baseline": "Beat Better Baseline",
            "significant": "Significant (95% CI)",
            "mean_skill_pct": "Mean Skill (%)",
        }
    )
    st.dataframe(
        display_df.style.format({"Mean Skill (%)": "{:.2f}%"}),
        width="stretch",
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# V2 Page 2: Station results
# ---------------------------------------------------------------------------
def render_v2_station_results() -> None:
    st.title("Station Results (v2)")
    st.caption("All 66 station, pollutant, and horizon targets from `results_v2/final_test_by_target.csv`.")

    st.warning(
        "**Statistical Note:** Stations in Kolkata and Howrah are geographically close and experience "
        "correlated air-quality episodes. The 66 target tests are **not** adjusted for multiple comparisons."
    )

    by_target = load_v2_csv("final_test_by_target.csv")
    stations = load_v2_csv("selected_stations_latest.csv")
    merged = by_target.merge(
        stations[["station_id", "station_name", "city_name"]],
        on="station_id",
        how="left",
    )
    merged["Target"] = merged["pollutant"] + " " + merged["horizon_h"].astype(str) + "h"
    merged["Station"] = merged["station_name"].str.replace(" - WBPCB", "", regex=False)

    st.subheader("Skill (%) Heatmap by Station and Target")
    pivot = merged.pivot(index="Station", columns="Target", values="skill_%")
    col_order = ["PM2.5 6h", "PM2.5 12h", "PM2.5 24h", "PM10 6h", "PM10 12h", "PM10 24h"]
    pivot = pivot[[c for c in col_order if c in pivot.columns]].sort_index()

    fig = px.imshow(
        pivot,
        text_auto=".1f",
        aspect="auto",
        color_continuous_scale="Blues",
        labels=dict(x="Pollutant & Horizon", y="Station", color="Skill (%)"),
        title="Final Test Skill (%) Across 11 Stations and 6 Targets",
    )
    st.plotly_chart(fig, width="stretch")

    if {"latitude", "longitude"}.issubset(stations.columns):
        st.subheader("Monitoring Stations Map (Kolkata & Howrah)")
        station_skill = by_target.groupby("station_id", as_index=False)["skill_%"].mean().rename(
            columns={"skill_%": "mean_skill_%"}
        )
        station_ids_stations = set(stations["station_id"].dropna())
        station_ids_targets = set(station_skill["station_id"].dropna())
        if station_ids_stations != station_ids_targets:
            missing_in_targets = sorted(station_ids_stations - station_ids_targets)
            missing_in_stations = sorted(station_ids_targets - station_ids_stations)
            st.warning(
                "Station IDs do not match between `selected_stations_latest.csv` and `final_test_by_target.csv`. "
                f"Missing in targets: {missing_in_targets}; missing in stations: {missing_in_stations}."
            )
        else:
            map_df = stations.drop_duplicates(subset=["station_id"]).merge(
                station_skill, on="station_id", how="inner"
            )
            map_df["Station"] = map_df["station_name"].str.replace(" - WBPCB", "", regex=False)
            center_lat = float(map_df["latitude"].mean())
            center_lon = float(map_df["longitude"].mean())
            map_fig = px.scatter_map(
                map_df,
                lat="latitude",
                lon="longitude",
                color="mean_skill_%",
                hover_name="Station",
                hover_data={"city_name": True, "mean_skill_%": ":.2f", "latitude": False, "longitude": False},
                color_continuous_scale="Blues",
                map_style="carto-positron",
                center={"lat": center_lat, "lon": center_lon},
                zoom=10,
                height=420,
                labels={"mean_skill_%": "Mean Skill (%)", "city_name": "City"},
            )
            map_fig.update_traces(marker=dict(size=14))
            map_fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
            st.plotly_chart(map_fig, width="stretch")

    st.subheader("All 66 Target Results")
    table_df = merged[
        [
            "station_id",
            "Station",
            "city_name",
            "pollutant",
            "horizon_h",
            "n",
            "model_MAE",
            "persistence_MAE",
            "seasonal_MAE",
            "best_baseline",
            "skill_%",
            "diff_CI_low",
            "diff_CI_high",
            "significant_gain",
        ]
    ].rename(
        columns={
            "station_id": "Station ID",
            "city_name": "City",
            "pollutant": "Pollutant",
            "horizon_h": "Horizon (h)",
            "n": "N",
            "model_MAE": "Model MAE",
            "persistence_MAE": "Persistence MAE",
            "seasonal_MAE": "Seasonal MAE",
            "best_baseline": "Best Baseline",
            "skill_%": "Skill (%)",
            "diff_CI_low": "CI Low",
            "diff_CI_high": "CI High",
            "significant_gain": "Significant",
        }
    )

    def highlight_sig(row):
        color = "background-color: rgba(34, 197, 94, 0.12)" if row["Significant"] else "background-color: rgba(239, 68, 68, 0.18)"
        return [color] * len(row)

    st.dataframe(
        table_df.style.apply(highlight_sig, axis=1).format(
            {
                "Model MAE": "{:.2f}",
                "Persistence MAE": "{:.2f}",
                "Seasonal MAE": "{:.2f}",
                "Skill (%)": "{:.2f}%",
                "CI Low": "{:.2f}",
                "CI High": "{:.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# V2 Page 3: Validation vs test
# ---------------------------------------------------------------------------
def render_v2_validation_vs_test() -> None:
    st.title("Validation vs. Final Test (v2)")
    st.caption(
        "Comparing `skill_%` from `results_v2/validation_by_target.csv` (`feature_set == 'full'`) "
        "against `results_v2/final_test_by_target.csv`."
    )

    val_df = load_v2_csv("validation_by_target.csv")
    val_full = val_df[val_df["feature_set"] == "full"][
        ["station_id", "pollutant", "horizon_h", "model_MAE", "skill_%"]
    ].rename(columns={"model_MAE": "val_MAE", "skill_%": "val_skill_%"})

    test_df = load_v2_csv("final_test_by_target.csv")[
        ["station_id", "pollutant", "horizon_h", "model_MAE", "skill_%", "significant_gain"]
    ].rename(columns={"model_MAE": "test_MAE", "skill_%": "test_skill_%"})

    stations = load_v2_csv("selected_stations_latest.csv")[["station_id", "station_name"]]
    merged = val_full.merge(test_df, on=["station_id", "pollutant", "horizon_h"], how="inner")
    merged = merged.merge(stations, on="station_id", how="left")
    merged["Station"] = merged["station_name"].str.replace(" - WBPCB", "", regex=False)
    merged["Target"] = merged["pollutant"] + " " + merged["horizon_h"].astype(str) + "h"

    c1, c2 = st.columns(2)
    with c1:
        st.metric("Mean Validation Skill (full)", f"{merged['val_skill_%'].mean():.2f}%")
        st.caption("Oct 2025 – Mar 2026")
    with c2:
        st.metric("Mean Final Test Skill (full)", f"{merged['test_skill_%'].mean():.2f}%")
        st.caption("Apr 2026 – Nov 2026")

    fig = px.scatter(
        merged,
        x="val_skill_%",
        y="test_skill_%",
        color="Target",
        hover_name="Station",
        hover_data=["station_id", "significant_gain"],
        title="Validation Skill (%) vs. Final Test Skill (%) Across All 66 Targets",
        labels={"val_skill_%": "Validation Skill (%)", "test_skill_%": "Final Test Skill (%)"},
    )
    max_val = max(merged["val_skill_%"].max(), merged["test_skill_%"].max()) + 2
    fig.add_shape(type="line", x0=0, y0=0, x1=max_val, y1=max_val, line=dict(dash="dash", color="gray"))
    fig.update_layout(height=480)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Target-by-Target Comparison")
    table_df = merged[
        ["station_id", "Station", "pollutant", "horizon_h", "val_skill_%", "test_skill_%", "val_MAE", "test_MAE", "significant_gain"]
    ].rename(
        columns={
            "station_id": "Station ID",
            "pollutant": "Pollutant",
            "horizon_h": "Horizon (h)",
            "val_skill_%": "Validation Skill (%)",
            "test_skill_%": "Test Skill (%)",
            "val_MAE": "Validation MAE",
            "test_MAE": "Test MAE",
            "significant_gain": "Test Significant",
        }
    )
    st.dataframe(
        table_df.style.format(
            {
                "Validation Skill (%)": "{:.2f}%",
                "Test Skill (%)": "{:.2f}%",
                "Validation MAE": "{:.2f}",
                "Test MAE": "{:.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# V2 Page 4: Month by month
# ---------------------------------------------------------------------------
def render_v2_monthly() -> None:
    st.title("Month-by-Month Performance (v2)")
    st.caption(
        "Monthly skill and bias across the final test period (2026-04 to 2026-11) from "
        "`results_v2/monthly_skill_matrix.csv` and `results_v2/monthly_by_pollutant_horizon.csv`."
    )

    st.warning(
        "**Key Seasonal Observations:**\n"
        "- **July (`2026-07`) is the weakest month** across all pollutant/horizon pairs (skill `1.8%` to `6.9%`).\n"
        "- **November (`2026-11`) has only 8 days** (test ends `2026-11-08 23:00`).\n"
        "- **November is systematically underpredicted:** `bias` in `monthly_by_pollutant_horizon.csv` is "
        "strongly negative (`-5.38` to `-12.50`) across all 6 pollutant/horizon pairs when concentrations are highest (cause not tested)."
    )

    matrix = load_v2_csv("monthly_skill_matrix.csv")
    monthly = load_v2_csv("monthly_by_pollutant_horizon.csv")

    st.subheader("Monthly Skill Matrix (%)")
    month_cols = [c for c in matrix.columns if c not in ("pollutant", "horizon_h")]
    st.dataframe(
        matrix.style.format({c: "{:.1f}%" for c in month_cols}),
        width="stretch",
        hide_index=True,
    )

    heatmap_path = RESULTS_V2_DIR / "monthly_skill_heatmap.png"
    if heatmap_path.exists():
        st.subheader("Monthly Skill Heatmap")
        st.image(str(heatmap_path), caption="Monthly skill (%) across pollutant and horizon (results_v2/monthly_skill_heatmap.png).")

    st.subheader("Monthly Bias and MAE Details")
    monthly_plot = monthly.copy()
    monthly_plot["Target"] = monthly_plot["pollutant"] + " " + monthly_plot["horizon_h"].astype(str) + "h"
    fig = px.bar(
        monthly_plot,
        x="month",
        y="bias",
        color="Target",
        barmode="group",
        title="Monthly Forecast Bias by Pollutant & Horizon (Negative = Underprediction)",
        labels={"month": "Month", "bias": "Bias"},
    )
    fig.add_hline(y=0, line_dash="dash", line_color="black")
    st.plotly_chart(fig, width="stretch")

    st.dataframe(
        monthly.style.format(
            {
                "mean_actual": "{:.2f}",
                "model_MAE": "{:.2f}",
                "persistence_MAE": "{:.2f}",
                "seasonal_MAE": "{:.2f}",
                "bias": "{:+.2f}",
                "skill_%": "{:.2f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# V2 Page 5: Forecast viewer
# ---------------------------------------------------------------------------
def render_v2_forecasts() -> None:
    st.title("Forecast Viewer (v2)")
    st.caption(
        "Final test predictions from `results_v2/final_test_predictions.csv` (cached). "
        "Missing hourly timestamps are left unplotted so lines are never drawn across time gaps."
    )

    preds = load_v2_predictions()
    by_target = load_v2_csv("final_test_by_target.csv").set_index(["station_id", "pollutant", "horizon_h"])
    names = station_lookup()

    c1, c2, c3 = st.columns(3)
    station_ids = sorted(preds["station_id"].unique().tolist())
    with c1:
        sel_station = st.selectbox(
            "Station",
            options=station_ids,
            format_func=lambda s: f"{names.get(s, s).replace(' - WBPCB', '')} ({s})",
        )
    with c2:
        sel_pollutant = st.selectbox("Pollutant", options=["PM2.5", "PM10"])
    with c3:
        sel_horizon = st.selectbox("Horizon (h)", options=[6, 12, 24])

    sub = preds[
        (preds["station_id"] == sel_station)
        & (preds["pollutant"] == sel_pollutant)
        & (preds["horizon_h"] == sel_horizon)
    ].sort_values("target_time")

    if sub.empty:
        st.warning("No forecast rows found for this selection.")
        return

    min_date = sub["target_time"].min().date()
    max_date = sub["target_time"].max().date()
    default_start = max(min_date, max_date - pd.Timedelta(days=30))
    slider_key = f"v2_date_range_{sel_station}_{sel_pollutant}_{sel_horizon}"
    if slider_key not in st.session_state:
        st.session_state[slider_key] = (default_start, max_date)

    b1, b2, b3, _ = st.columns([1, 1, 1, 5])
    if b1.button("7 d"):
        st.session_state[slider_key] = (max(min_date, max_date - pd.Timedelta(days=7)), max_date)
    if b2.button("30 d"):
        st.session_state[slider_key] = (default_start, max_date)
    if b3.button("All"):
        st.session_state[slider_key] = (min_date, max_date)

    date_range = st.slider(
        "Filter Date Range",
        min_value=min_date,
        max_value=max_date,
        key=slider_key,
    )
    mask = (sub["target_time"].dt.date >= date_range[0]) & (sub["target_time"].dt.date <= date_range[1])
    sub = sub[mask]

    if not sub.empty:
        full_index = pd.date_range(sub["target_time"].min(), sub["target_time"].max(), freq="1h")
        sub_gapped = sub.set_index("target_time").reindex(full_index).reset_index().rename(columns={"index": "target_time"})
    else:
        sub_gapped = sub

    # Precomputed metrics from final_test_by_target.csv
    st.markdown("**Full test period (all dates)**")
    row = by_target.loc[(sel_station, sel_pollutant, sel_horizon)]
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Model MAE", f"{row['model_MAE']:.2f}")
    with m2:
        st.metric("Persistence MAE", f"{row['persistence_MAE']:.2f}")
    with m3:
        st.metric("Seasonal MAE", f"{row['seasonal_MAE']:.2f}")
    with m4:
        st.metric("Skill (%)", f"{row['skill_%']:.2f}%")
        st.caption(f"Significant: {row['significant_gain']}")
    st.caption(
        "These cards use the full test period and do not change with the date slider. "
        "The chart below shows only the selected range."
    )

    series_options = st.multiselect(
        "Series to Display",
        options=["actual", "pred", "persistence", "seasonal"],
        default=["actual", "pred"],
    )

    color_map = {"actual": "#111827", "pred": "#2563eb", "persistence": "#f59e0b", "seasonal": "#6b7280"}
    dash_map = {"actual": "solid", "pred": "solid", "persistence": "dot", "seasonal": "dash"}
    label_map = {"actual": "Actual", "pred": "Model (pred)", "persistence": "Persistence", "seasonal": "Seasonal"}

    fig = go.Figure()
    for col in series_options:
        fig.add_trace(
            go.Scatter(
                x=sub_gapped["target_time"],
                y=sub_gapped[col],
                mode="lines",
                name=label_map[col],
                line=dict(color=color_map[col], dash=dash_map[col], width=2 if col in ("actual", "pred") else 1.5),
                connectgaps=False,
            )
        )

    st.plotly_chart(
        fig.update_layout(
            title=f"{names.get(sel_station, sel_station).replace(' - WBPCB', '')} — {sel_pollutant} ({sel_horizon}h)",
            xaxis_title="Target Time",
            yaxis_title=f"{sel_pollutant} Concentration",
            hovermode="x unified",
            height=480,
        ),
        width="stretch",
    )

    gap_count = int(sub_gapped["actual"].isna().sum())
    st.caption(f"Showing {len(sub)} forecast hours ({gap_count} missing hourly timestamps left blank).")


# ---------------------------------------------------------------------------
# V2 Page 6: Explainability
# ---------------------------------------------------------------------------
def render_v2_explainability() -> None:
    st.title("Model Explainability (v2 SHAP)")
    st.warning(
        "**Important Caveats:**\n"
        "- SHAP values were computed on **validation data** using models refit on the **training period only**, "
        "not the final train+validation fit.\n"
        "- SHAP shows **model reliance** (which feature groups the model used), **not** real-world physical causes.\n"
        "- Correlated features share credit, and `target_doy_cos` may act as a season marker."
    )

    shares = load_v2_csv("shap_v2_group_shares.csv").rename(columns={"Unnamed: 0": "Model"})
    top_feats = load_v2_csv("shap_v2_top_features.csv").rename(columns={"Unnamed: 0": "Model", "top_4_features": "Top 4 Features"})

    group_cols = [c for c in shares.columns if c != "Model"]
    melted = shares.melt(id_vars=["Model"], value_vars=group_cols, var_name="Feature Group", value_name="Share (%)")

    st.subheader("Feature Group Reliance Shares (%)")
    fig = px.bar(
        melted,
        x="Model",
        y="Share (%)",
        color="Feature Group",
        barmode="stack",
        title="SHAP Feature Group Shares (%) Across Pollutant & Horizon Models",
    )
    fig.update_layout(xaxis_title="", yaxis_title="Share of Total |SHAP| (%)")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Top 4 Features per Model")
    st.dataframe(top_feats, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# V2 Page 7: Feature test and data quality
# ---------------------------------------------------------------------------
def render_v2_features_and_quality() -> None:
    st.title("Feature Set Ablation & Data Quality (v2)")
    st.caption(
        "Validation feature-set comparisons (`results_v2/feature_set_summary.csv` and "
        "`results_v2/feature_set_summary_first_run.csv`) and train/validation data quality "
        "(`results_v2/v2_quality_summary_train_validation.csv`)."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Validation Feature Set Summary (Final Run)")
        fs = load_v2_csv("feature_set_summary.csv")
        st.dataframe(fs.style.format({"mean_skill_pct": "{:.2f}%"}), width="stretch", hide_index=True)
    with col2:
        st.subheader("Validation Feature Set Summary (First Run)")
        fs_first = load_v2_csv("feature_set_summary_first_run.csv")
        st.dataframe(fs_first.style.format({"mean_skill_pct": "{:.2f}%"}), width="stretch", hide_index=True)

    st.info(
        "In the final validation run, all three feature sets (`pm_only`, `pm_weather`, `full`) beat the better "
        "baseline on all 66 targets, with `full` achieving the highest mean skill (`12.60%`, `65/66` significant) "
        "compared to `pm_weather` (`12.46%`) and `pm_only` (`12.02%`)."
    )

    st.subheader("Train & Validation Data Quality Summary")
    qual = load_v2_csv("v2_quality_summary_train_validation.csv")
    names = station_lookup()
    qual["station_name"] = qual["station_id"].map(lambda s: names.get(s, s).replace(" - WBPCB", ""))

    station_filter = st.multiselect(
        "Filter by Station",
        options=sorted(qual["station_id"].unique()),
        default=sorted(qual["station_id"].unique()),
        format_func=lambda s: f"{names.get(s, s).replace(' - WBPCB', '')} ({s})",
    )
    filtered_qual = qual[qual["station_id"].isin(station_filter)]
    st.dataframe(
        filtered_qual[
            ["station_id", "station_name", "variable", "available_%", "min", "max", "outside_physical_range", "longest_repeat_hours"]
        ].style.format({"available_%": "{:.1f}%", "min": "{:.2f}", "max": "{:.2f}"}),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Long repeat runs for rainfall (RF) are periods with zero rain, not sensor faults. "
        "Repeats are flagged for review, not removed."
    )


# ===========================================================================
# VERSION 1 PAGES (EARLIER NEGATIVE RESULT — 2 OF 6 PASSED)
# ===========================================================================
def render_v1_overview() -> None:
    st.subheader("V1 Overview — Earlier Evaluation (2 of 6 Passed)")
    st.caption("Metrics read directly from `results/final_test_metrics.csv`.")

    metrics = enrich_v1_candidates(load_v1_csv("final_test_metrics.csv"))
    total = len(metrics)
    successes = int(metrics["success"].sum())
    failures = total - successes

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Final Test Pass Rate", f"{successes} of {total}")
        st.caption(f"{failures} failed")
    with col2:
        st.metric("Beat Both Baselines (Success)", f"{successes} candidates")
        st.caption("C05, C06")
    with col3:
        st.metric("Did Not Beat Best Baseline (Fail)", f"{failures} candidates")
        st.caption("C01, C02, C03, C04")

    st.warning(
        "**Earlier Result (v1):** The model beat both persistence and seasonal baselines in only **2 of 6** candidates "
        "(**C05** Bidhannagar PM2.5 6h and **C06** Bidhannagar PM2.5 12h). In **C01–C04**, persistence achieved a lower MAE."
    )

    melted = metrics.melt(
        id_vars=["candidate_id", "station", "pollutant", "horizon_h", "success"],
        value_vars=["model", "persistence", "seasonal"],
        var_name="Method",
        value_name="MAE",
    )
    melted["Candidate"] = melted["candidate_id"] + " (" + melted["station"] + " " + melted["pollutant"] + " " + melted["horizon_h"].astype(str) + "h)"

    fig = px.bar(
        melted,
        x="Candidate",
        y="MAE",
        color="Method",
        barmode="group",
        color_discrete_map={"model": "#2563eb", "persistence": "#f59e0b", "seasonal": "#6b7280"},
        title="V1 Final Test MAE by Candidate (Lower is Better)",
    )
    fig.update_layout(xaxis_title="", yaxis_title="MAE", legend_title="Method")
    st.plotly_chart(fig, width="stretch")

    display_df = metrics[
        ["candidate_id", "station", "pollutant", "horizon_h", "windows", "model", "persistence", "seasonal", "RMSE", "bias_pred_minus_actual", "gain_vs_best_%", "success"]
    ].rename(
        columns={
            "candidate_id": "Candidate",
            "station": "Station",
            "pollutant": "Pollutant",
            "horizon_h": "Horizon (h)",
            "windows": "Windows",
            "model": "Model MAE",
            "persistence": "Persistence MAE",
            "seasonal": "Seasonal MAE",
            "bias_pred_minus_actual": "Bias (Pred - Actual)",
            "gain_vs_best_%": "Gain vs Best (%)",
            "success": "Beat Both Baselines",
        }
    )

    def highlight_status(row):
        color = "background-color: rgba(34, 197, 94, 0.15)" if row["Beat Both Baselines"] else "background-color: rgba(239, 68, 68, 0.15)"
        return [color] * len(row)

    st.dataframe(
        display_df.style.apply(highlight_status, axis=1).format(
            {"Model MAE": "{:.2f}", "Persistence MAE": "{:.2f}", "Seasonal MAE": "{:.2f}", "RMSE": "{:.2f}", "Bias (Pred - Actual)": "{:+.2f}", "Gain vs Best (%)": "{:+.2f}%"}
        ),
        width="stretch",
        hide_index=True,
    )


def render_v1_validation_vs_test() -> None:
    st.subheader("V1 Validation vs. Final Test")
    val_df = load_v1_csv("baseline_comparison.csv")
    val_all = val_df[val_df["subset"] == "all"][["candidate_id", "model", "gain_vs_best_%"]].rename(
        columns={"model": "val_model_mae", "gain_vs_best_%": "val_gain_%"}
    )
    test_df = load_v1_csv("final_test_metrics.csv")[["candidate_id", "model", "gain_vs_best_%", "success"]].rename(
        columns={"model": "test_model_mae", "gain_vs_best_%": "test_gain_%"}
    )
    merged = enrich_v1_candidates(val_all.merge(test_df, on="candidate_id", how="inner"))
    merged["Candidate"] = merged["candidate_id"] + " (" + merged["station"] + " " + merged["pollutant"] + " " + merged["horizon_h"].astype(str) + "h)"

    plot_df = merged.melt(
        id_vars=["Candidate", "candidate_id", "success"],
        value_vars=["val_gain_%", "test_gain_%"],
        var_name="Split",
        value_name="Gain vs Best Baseline (%)",
    )
    plot_df["Split"] = plot_df["Split"].map({"val_gain_%": "Validation (all)", "test_gain_%": "Final Test"})
    fig = px.bar(
        plot_df,
        x="Candidate",
        y="Gain vs Best Baseline (%)",
        color="Split",
        barmode="group",
        color_discrete_map={"Validation (all)": "#38bdf8", "Final Test": "#ef4444"},
        title="V1 Gain vs. Best Baseline (%): Validation vs. Final Test",
    )
    fig.add_hline(y=0, line_dash="dash", line_color="black")
    st.plotly_chart(fig, width="stretch")

    st.dataframe(
        merged[["candidate_id", "station", "pollutant", "horizon_h", "val_gain_%", "test_gain_%", "val_model_mae", "test_model_mae", "success"]].style.format(
            {"val_gain_%": "{:+.2f}%", "test_gain_%": "{:+.2f}%", "val_model_mae": "{:.2f}", "test_model_mae": "{:.2f}"}
        ),
        width="stretch",
        hide_index=True,
    )


def render_v1_forecasts() -> None:
    st.subheader("V1 Final Test Forecasts")
    forecasts = load_v1_forecasts()
    metrics = load_v1_csv("final_test_metrics.csv").set_index("candidate_id")

    col1, col2 = st.columns([2, 1])
    with col1:
        selected_cid = st.selectbox("Select Candidate", options=list(V1_CANDIDATE_META.keys()), format_func=lambda c: V1_CANDIDATE_META[c]["label"])
    horizon = V1_CANDIDATE_META[selected_cid]["horizon"]
    with col2:
        selected_lead = st.selectbox(f"Select Forecast Lead (1 to {horizon}h)", options=list(range(1, horizon + 1)), format_func=lambda k: f"Lead +{k}h")

    sub = forecasts[(forecasts["candidate_id"] == selected_cid) & (forecasts["lead"] == selected_lead)].sort_values("target_time")
    min_date, max_date = sub["target_time"].min().date(), sub["target_time"].max().date()
    date_range = st.slider("Filter Date Range", min_value=min_date, max_value=max_date, value=(min_date, max_date))
    sub = sub[(sub["target_time"].dt.date >= date_range[0]) & (sub["target_time"].dt.date <= date_range[1])]

    if not sub.empty:
        full_index = pd.date_range(sub["target_time"].min(), sub["target_time"].max(), freq="1h")
        sub_gapped = sub.set_index("target_time").reindex(full_index).reset_index().rename(columns={"index": "target_time"})
    else:
        sub_gapped = sub

    row = metrics.loc[selected_cid]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Candidate Test Result", "Pass" if row["success"] else "Fail")
    m2.metric("Model MAE (all leads)", f"{row['model']:.2f}")
    m3.metric("Persistence MAE (all leads)", f"{row['persistence']:.2f}")
    m4.metric("Gain vs Best (%)", f"{row['gain_vs_best_%']:+.2f}%")

    fig = go.Figure()
    for col, color, dash in [("actual", "#111827", "solid"), ("model", "#2563eb", "solid"), ("persistence", "#f59e0b", "dot"), ("seasonal", "#6b7280", "dash")]:
        fig.add_trace(go.Scatter(x=sub_gapped["target_time"], y=sub_gapped[col], mode="lines", name=col.capitalize(), line=dict(color=color, dash=dash, width=2 if col in ("actual", "model") else 1.5), connectgaps=False))
    fig.update_layout(title=f"{V1_CANDIDATE_META[selected_cid]['label']} — Lead +{selected_lead}h", xaxis_title="Target Time", yaxis_title=f"{V1_CANDIDATE_META[selected_cid]['pollutant']} Concentration", hovermode="x unified", height=450)
    st.plotly_chart(fig, width="stretch")


def render_v1_explainability() -> None:
    st.subheader("V1 Model Explainability (SHAP)")
    st.warning("SHAP values measure **model reliance**, not real-world physical causes. Computed on validation data, not on the final test period.")
    shap_df = enrich_v1_candidates(load_v1_csv("shap_summary.csv"))
    st.dataframe(
        shap_df.style.format({"latest_hour_%": "{:.1f}%", "last_6_hours_%": "{:.1f}%", "same_pollutant_%": "{:.1f}%"}),
        width="stretch",
        hide_index=True,
    )
    shap_img = RESULTS_V1_DIR / "shap_by_hour.png"
    if shap_img.exists():
        st.image(str(shap_img), caption="V1 SHAP feature reliance across forecast hours (results/shap_by_hour.png).")


def render_v1_data_quality() -> None:
    st.subheader("V1 Data Quality and Limits")
    c9_df = enrich_v1_candidates(load_v1_csv("c9_candidate_impact.csv"))
    st.dataframe(
        c9_df.style.format({"MAE": "{:.2f}", "RMSE": "{:.2f}", "bias_actual_minus_pred": "{:+.2f}"}),
        width="stretch",
        hide_index=True,
    )
    st.markdown(
        """
- **Limited test generalization (2 of 6 passed):** Only C05 and C06 beat both baselines on the final test set; C01–C04 underperformed persistence.
- **Heavy reliance on recent hours & seasonal shift:** Training data covered Oct–Dec 2024 and Apr–Jun 2025, while the v1 test period (29 Jul–1 Sep 2025) was a different season.
- **Extreme flagged episodes in C01:** 15 flagged hours with MAE 160.36 vs 28.40 without flagged.
        """
    )


def render_v1_section() -> None:
    st.title("Version 1 (Earlier Evaluation — 2 of 6 Passed)")
    st.info(
        "This section preserves the earlier Version 1 evaluation (`results/`), where **2 of 6** candidates "
        "(`C05` and `C06`) beat both baselines on the final test period (`2025-07-29` to `2025-09-01`)."
    )
    v1_tab = st.radio(
        "Version 1 Sub-page",
        options=[
            "1. Overview",
            "2. Validation vs test",
            "3. Forecasts",
            "4. Explainability",
            "5. Data quality and limits",
        ],
        horizontal=True,
    )
    if v1_tab == "1. Overview":
        render_v1_overview()
    elif v1_tab == "2. Validation vs test":
        render_v1_validation_vs_test()
    elif v1_tab == "3. Forecasts":
        render_v1_forecasts()
    elif v1_tab == "4. Explainability":
        render_v1_explainability()
    elif v1_tab == "5. Data quality and limits":
        render_v1_data_quality()


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
def main() -> None:
    st.sidebar.title("AirSense Dashboard")
    st.sidebar.markdown("Kolkata & Howrah PM2.5 / PM10 Forecasting")

    page = st.sidebar.radio(
        "Navigate",
        options=[
            "1. Overview (v2)",
            "2. Station results",
            "3. Validation vs test",
            "4. Month by month",
            "5. Forecast viewer",
            "6. Explainability",
            "7. Feature test and data quality",
            "8. Version 1 (earlier result)",
            "9. Forecast now (replay mode)",
            "10. City map (replay mode)",
        ],
    )

    st.sidebar.divider()
    v2_summary = load_v2_csv("final_test_summary.csv")
    v2_beat = int(v2_summary["beat_baseline"].sum())
    v2_sig = int(v2_summary["significant"].sum())
    v2_total = int(v2_summary["targets"].sum())
    st.sidebar.markdown(f"**v2 Final Test:** {v2_beat} / {v2_total} beat baseline ({v2_sig} significant)")

    v1_metrics = load_v1_csv("final_test_metrics.csv")
    v1_passed = int(v1_metrics["success"].sum())
    st.sidebar.caption(f"Version 1 (earlier result): {v1_passed} / {len(v1_metrics)} passed")
    st.sidebar.caption("Pages 1-8 read precomputed results; pages 9 and 10 run the saved models on local data.")

    if page == "1. Overview (v2)":
        render_v2_overview()
    elif page == "2. Station results":
        render_v2_station_results()
    elif page == "3. Validation vs test":
        render_v2_validation_vs_test()
    elif page == "4. Month by month":
        render_v2_monthly()
    elif page == "5. Forecast viewer":
        render_v2_forecasts()
    elif page == "6. Explainability":
        render_v2_explainability()
    elif page == "7. Feature test and data quality":
        render_v2_features_and_quality()
    elif page == "8. Version 1 (earlier result)":
        render_v1_section()
    elif page == "9. Forecast now (replay mode)":
        # imported here so the other pages still work without the model packages
        from airsense_replay_page import render_replay

        render_replay()
    elif page == "10. City map (replay mode)":
        from airsense_map_page import render_map

        render_map()


if __name__ == "__main__":
    main()
