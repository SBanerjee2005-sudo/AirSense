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

RESULTS_DIR = Path(__file__).parent / "results"

CANDIDATE_META = {
    "C01": {"station": "Padmapukur", "pollutant": "PM10", "horizon": 6, "label": "C01 — Padmapukur PM10 (6h)"},
    "C02": {"station": "Victoria", "pollutant": "PM2.5", "horizon": 6, "label": "C02 — Victoria PM2.5 (6h)"},
    "C03": {"station": "Victoria", "pollutant": "PM10", "horizon": 12, "label": "C03 — Victoria PM10 (12h)"},
    "C04": {"station": "Victoria", "pollutant": "PM2.5", "horizon": 12, "label": "C04 — Victoria PM2.5 (12h)"},
    "C05": {"station": "Bidhannagar", "pollutant": "PM2.5", "horizon": 6, "label": "C05 — Bidhannagar PM2.5 (6h)"},
    "C06": {"station": "Bidhannagar", "pollutant": "PM2.5", "horizon": 12, "label": "C06 — Bidhannagar PM2.5 (12h)"},
}


# ---------------------------------------------------------------------------
# Data Loading (reads ONLY from results/)
# ---------------------------------------------------------------------------
@st.cache_data
def load_csv(filename: str) -> pd.DataFrame:
    path = RESULTS_DIR / filename
    return pd.read_csv(path)


@st.cache_data
def load_forecasts() -> pd.DataFrame:
    df = pd.read_csv(RESULTS_DIR / "final_test_forecasts.csv")
    df["target_time"] = pd.to_datetime(df["target_time"])
    # Derive 1-based lead from consecutive row order within each candidate
    horizons = df["candidate_id"].map(lambda c: CANDIDATE_META[c]["horizon"])
    df["lead"] = df.groupby("candidate_id").cumcount() % horizons + 1
    return df


def enrich_candidates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["station"] = out["candidate_id"].map(lambda c: CANDIDATE_META[c]["station"])
    out["pollutant"] = out["candidate_id"].map(lambda c: CANDIDATE_META[c]["pollutant"])
    out["horizon_h"] = out["candidate_id"].map(lambda c: CANDIDATE_META[c]["horizon"])
    return out


# ---------------------------------------------------------------------------
# Page 1: Overview
# ---------------------------------------------------------------------------
def render_overview() -> None:
    st.title("AirSense: Final Test Overview")
    st.caption(
        "PM2.5 and PM10 forecasting for monitoring stations in Kolkata and Howrah. "
        "All metrics below are read directly from `results/final_test_metrics.csv`."
    )

    metrics = enrich_candidates(load_csv("final_test_metrics.csv"))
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
        "**Honest Result:** The model beat both persistence and seasonal baselines in only **2 of 6** candidates "
        "(**C05** Bidhannagar PM2.5 6h and **C06** Bidhannagar PM2.5 12h). In the other **4 of 6** candidates "
        "(C01–C04), the persistence baseline achieved a lower MAE on the final test set."
    )

    st.subheader("Model vs. Baselines (Final Test MAE)")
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
        color_discrete_map={
            "model": "#2563eb",
            "persistence": "#f59e0b",
            "seasonal": "#6b7280",
        },
        title="Final Test MAE by Candidate (Lower is Better)",
    )
    fig.update_layout(xaxis_title="", yaxis_title="MAE", legend_title="Method")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Final Test Metrics Table")
    display_df = metrics[
        [
            "candidate_id",
            "station",
            "pollutant",
            "horizon_h",
            "windows",
            "model",
            "persistence",
            "seasonal",
            "RMSE",
            "bias_pred_minus_actual",
            "gain_vs_best_%",
            "success",
        ]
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
            {
                "Model MAE": "{:.2f}",
                "Persistence MAE": "{:.2f}",
                "Seasonal MAE": "{:.2f}",
                "RMSE": "{:.2f}",
                "Bias (Pred - Actual)": "{:+.2f}",
                "Gain vs Best (%)": "{:+.2f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# Page 2: Validation vs Test
# ---------------------------------------------------------------------------
def render_validation_vs_test() -> None:
    st.title("Validation vs. Final Test")
    st.caption(
        "Comparing `gain_vs_best_%` per candidate from `results/baseline_comparison.csv` (subset `all`) "
        "against `results/final_test_metrics.csv`."
    )

    val_df = load_csv("baseline_comparison.csv")
    val_all = val_df[val_df["subset"] == "all"][["candidate_id", "model", "persistence", "seasonal", "gain_vs_best_%"]].rename(
        columns={
            "model": "val_model_mae",
            "persistence": "val_persistence_mae",
            "seasonal": "val_seasonal_mae",
            "gain_vs_best_%": "val_gain_%",
        }
    )

    test_df = load_csv("final_test_metrics.csv")[["candidate_id", "model", "persistence", "seasonal", "gain_vs_best_%", "success"]].rename(
        columns={
            "model": "test_model_mae",
            "persistence": "test_persistence_mae",
            "seasonal": "test_seasonal_mae",
            "gain_vs_best_%": "test_gain_%",
        }
    )

    merged = enrich_candidates(val_all.merge(test_df, on="candidate_id", how="inner"))
    merged["Candidate"] = (
        merged["candidate_id"] + " (" + merged["station"] + " " + merged["pollutant"] + " " + merged["horizon_h"].astype(str) + "h)"
    )

    st.info(
        "**Key Observation:** On the validation set (`subset = all`), all 6 candidates showed positive gains "
        "over the best baseline (+1.90% to +10.70%). On the final test set, 4 candidates dropped to negative "
        "gains (-8.04% to -12.70%), and only **C05** (+2.91%) and **C06** (+8.15%) remained positive."
    )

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
        title="Gain vs. Best Baseline (%): Validation vs. Final Test",
    )
    fig.add_hline(y=0, line_dash="dash", line_color="black", annotation_text="0% (Break-even)")
    fig.update_layout(xaxis_title="", yaxis_title="Gain vs Best Baseline (%)")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Side-by-Side Comparison")
    table_df = merged[
        [
            "candidate_id",
            "station",
            "pollutant",
            "horizon_h",
            "val_gain_%",
            "test_gain_%",
            "val_model_mae",
            "test_model_mae",
            "success",
        ]
    ].rename(
        columns={
            "candidate_id": "Candidate",
            "station": "Station",
            "pollutant": "Pollutant",
            "horizon_h": "Horizon (h)",
            "val_gain_%": "Validation Gain (%)",
            "test_gain_%": "Test Gain (%)",
            "val_model_mae": "Validation Model MAE",
            "test_model_mae": "Test Model MAE",
            "success": "Test Success",
        }
    )
    st.dataframe(
        table_df.style.format(
            {
                "Validation Gain (%)": "{:+.2f}%",
                "Test Gain (%)": "{:+.2f}%",
                "Validation Model MAE": "{:.2f}",
                "Test Model MAE": "{:.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )


# ---------------------------------------------------------------------------
# Page 3: Forecasts
# ---------------------------------------------------------------------------
def render_forecasts() -> None:
    st.title("Final Test Forecasts")
    st.caption(
        "Time series from `results/final_test_forecasts.csv`. Consecutive windows overlap, so selecting a single "
        "forecast lead ensures each timestamp appears once. Missing hours are left unplotted (no lines across gaps)."
    )

    forecasts = load_forecasts()
    metrics = load_csv("final_test_metrics.csv").set_index("candidate_id")

    col1, col2 = st.columns([2, 1])
    with col1:
        selected_cid = st.selectbox(
            "Select Candidate",
            options=list(CANDIDATE_META.keys()),
            format_func=lambda c: CANDIDATE_META[c]["label"],
        )
    horizon = CANDIDATE_META[selected_cid]["horizon"]
    with col2:
        selected_lead = st.selectbox(
            f"Select Forecast Lead (1 to {horizon}h)",
            options=list(range(1, horizon + 1)),
            format_func=lambda k: f"Lead +{k}h",
        )

    sub = forecasts[(forecasts["candidate_id"] == selected_cid) & (forecasts["lead"] == selected_lead)].copy()
    sub = sub.sort_values("target_time")

    min_date = sub["target_time"].min().date()
    max_date = sub["target_time"].max().date()
    date_range = st.slider(
        "Filter Date Range",
        min_value=min_date,
        max_value=max_date,
        value=(min_date, max_date),
    )
    mask = (sub["target_time"].dt.date >= date_range[0]) & (sub["target_time"].dt.date <= date_range[1])
    sub = sub[mask]

    # Reindex onto a complete hourly grid so time gaps become NaN (never connected by lines)
    if not sub.empty:
        full_index = pd.date_range(sub["target_time"].min(), sub["target_time"].max(), freq="1h")
        sub_gapped = sub.set_index("target_time").reindex(full_index).reset_index().rename(columns={"index": "target_time"})
    else:
        sub_gapped = sub

    # Show precomputed candidate summary metrics from final_test_metrics.csv
    row = metrics.loc[selected_cid]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Candidate Test Result", "Pass" if row["success"] else "Fail")
    m2.metric("Model MAE (all leads)", f"{row['model']:.2f}")
    m3.metric("Persistence MAE (all leads)", f"{row['persistence']:.2f}")
    m4.metric("Gain vs Best (%)", f"{row['gain_vs_best_%']:+.2f}%")

    series_options = st.multiselect(
        "Series to Display",
        options=["actual", "model", "persistence", "seasonal"],
        default=["actual", "model", "persistence", "seasonal"],
    )

    color_map = {
        "actual": "#111827",
        "model": "#2563eb",
        "persistence": "#f59e0b",
        "seasonal": "#6b7280",
    }
    dash_map = {
        "actual": "solid",
        "model": "solid",
        "persistence": "dot",
        "seasonal": "dash",
    }

    fig = go.Figure()
    for col in series_options:
        fig.add_trace(
            go.Scatter(
                x=sub_gapped["target_time"],
                y=sub_gapped[col],
                mode="lines",
                name=col.capitalize(),
                line=dict(color=color_map[col], dash=dash_map[col], width=2 if col in ("actual", "model") else 1.5),
                connectgaps=False,
            )
        )

    fig.update_layout(
        title=f"{CANDIDATE_META[selected_cid]['label']} — Lead +{selected_lead}h",
        xaxis_title="Target Time",
        yaxis_title=f"{CANDIDATE_META[selected_cid]['pollutant']} Concentration",
        hovermode="x unified",
        height=480,
    )
    st.plotly_chart(fig, width="stretch")

    gap_count = int(sub_gapped["actual"].isna().sum())
    st.caption(
        f"Showing {len(sub)} forecast points for Lead +{selected_lead}h "
        f"({gap_count} missing hourly timestamps left blank to avoid drawing lines across gaps)."
    )


# ---------------------------------------------------------------------------
# Page 4: Explainability
# ---------------------------------------------------------------------------
def render_explainability() -> None:
    st.title("Model Explainability (SHAP)")
    st.warning(
        "**Important Caveat:** SHAP values measure **model reliance** — how much the trained model depends on "
        "each group of input features when making predictions. They do **not** establish real-world physical causes. "
        "SHAP values were computed on validation data, not on the final test period."
    )

    shap_df = enrich_candidates(load_csv("shap_summary.csv"))

    st.subheader("Feature Group Reliance by Candidate")
    melted = shap_df.melt(
        id_vars=["candidate_id", "station", "pollutant", "horizon_h"],
        value_vars=["latest_hour_%", "last_6_hours_%", "same_pollutant_%"],
        var_name="Feature Group",
        value_name="SHAP Share (%)",
    )
    melted["Feature Group"] = melted["Feature Group"].map(
        {
            "latest_hour_%": "Latest Hour (%)",
            "last_6_hours_%": "Last 6 Hours (%)",
            "same_pollutant_%": "Same Pollutant (%)",
        }
    )
    melted["Candidate"] = melted["candidate_id"] + " (" + melted["station"] + " " + melted["pollutant"] + " " + melted["horizon_h"].astype(str) + "h)"

    fig = px.bar(
        melted,
        x="Candidate",
        y="SHAP Share (%)",
        color="Feature Group",
        barmode="group",
        title="SHAP Reliance Share (%) by Feature Group",
    )
    fig.update_layout(xaxis_title="", yaxis_title="Share of Total |SHAP| (%)")
    st.plotly_chart(fig, width="stretch")

    st.subheader("SHAP Summary Table")
    display_shap = shap_df[
        ["candidate_id", "station", "pollutant", "horizon_h", "latest_hour_%", "last_6_hours_%", "same_pollutant_%"]
    ].rename(
        columns={
            "candidate_id": "Candidate",
            "station": "Station",
            "pollutant": "Pollutant",
            "horizon_h": "Horizon (h)",
            "latest_hour_%": "Latest Hour (%)",
            "last_6_hours_%": "Last 6 Hours (%)",
            "same_pollutant_%": "Same Pollutant (%)",
        }
    )
    st.dataframe(
        display_shap.style.format(
            {
                "Latest Hour (%)": "{:.1f}%",
                "Last 6 Hours (%)": "{:.1f}%",
                "Same Pollutant (%)": "{:.1f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.subheader("SHAP Reliance by Forecast Hour")
    shap_img = RESULTS_DIR / "shap_by_hour.png"
    if shap_img.exists():
        st.image(str(shap_img), caption="SHAP feature reliance across forecast hours (from results/shap_by_hour.png).")
    else:
        st.error("`results/shap_by_hour.png` not found.")


# ---------------------------------------------------------------------------
# Page 5: Data Quality and Limits
# ---------------------------------------------------------------------------
def render_data_quality() -> None:
    st.title("Data Quality and Limits")
    st.caption("Flagged-observation impact from `results/c9_candidate_impact.csv` and key project limitations.")

    c9_df = enrich_candidates(load_csv("c9_candidate_impact.csv"))

    st.subheader("Flagged Data Impact (C9 Check)")
    st.markdown(
        "In `c9_candidate_impact.csv`, **C01 (Padmapukur PM10 6h)** stands out: 75 forecasts (15 unique hours) "
        "were flagged as anomalous, with MAE **160.36** on flagged hours alone versus **28.40** without flagged hours "
        "(**31.76** overall). Candidates **C02–C06** have identical `all` and `without_flagged` rows in this summary."
    )

    display_c9 = c9_df[
        ["candidate_id", "station", "pollutant", "horizon_h", "subset", "forecasts", "unique_hours", "MAE", "RMSE", "bias_actual_minus_pred"]
    ].rename(
        columns={
            "candidate_id": "Candidate",
            "station": "Station",
            "pollutant": "Pollutant",
            "horizon_h": "Horizon (h)",
            "subset": "Subset",
            "forecasts": "Forecasts",
            "unique_hours": "Unique Hours",
            "bias_actual_minus_pred": "Bias (Actual - Pred)",
        }
    )
    st.dataframe(
        display_c9.style.format(
            {
                "MAE": "{:.2f}",
                "RMSE": "{:.2f}",
                "Bias (Actual - Pred)": "{:+.2f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Key Limitations")
    st.markdown(
        """
- **Limited test generalization (2 of 6 passed):** Although all 6 candidates beat the best baseline on validation (`subset = all`), only **C05** (+2.91%) and **C06** (+8.15%) beat both persistence and seasonal baselines on the final test set. **C01–C04** underperformed persistence by 8.04% to 12.70%.
- **Heavy reliance on recent hours:** SHAP summaries show heavy reliance on the latest hour (37.9%–68.9%) and last 6 hours (45.1%–75.8%), which may help explain why the models struggle to consistently outperform simple persistence.
- **Seasonal shift:** Training data covers Oct-Dec 2024 and Apr-Jun 2025. The final test period (29 Jul-1 Sep 2025) is a different season, which may explain why validation gains did not carry over.
- **SHAP is not causal:** Feature importance reflects what the model learned to rely on, not physical emission or meteorological causes.
- **Extreme flagged episodes in C01:** Padmapukur PM10 includes 15 flagged hours with very large errors (MAE 160.36, RMSE 261.98), which heavily skew overall error metrics when all observations are retained.
- **Frozen evaluation:** Results reflect saved models and training-period scalers evaluated on post-`2025-07-29 03:00` windows without retraining or test-set tuning.
- **Limited scope and no weather inputs:** Only six station/pollutant/horizon candidates at three stations were tested, with no weather inputs.
- **Overlapping test windows:** Test windows overlap, so results are not independent, and no significance test was done.
- **Selection bias:** The candidates were shortlisted using validation results.
- **Unreviewed post-cutoff data:** The post-cutoff data was not separately quality-reviewed.
        """
    )


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
def main() -> None:
    st.sidebar.title("AirSense Dashboard")
    st.sidebar.markdown("Kolkata & Howrah PM2.5 / PM10 Forecasting")

    page = st.sidebar.radio(
        "Navigate",
        options=[
            "1. Overview",
            "2. Validation vs test",
            "3. Forecasts",
            "4. Explainability",
            "5. Data quality and limits",
        ],
    )

    st.sidebar.divider()
    test_metrics = load_csv("final_test_metrics.csv")
    passed_count = int(test_metrics["success"].sum())
    total_count = len(test_metrics)
    st.sidebar.markdown(f"**Final Test Score:** {passed_count} / {total_count} passed")
    st.sidebar.caption("Reads only precomputed files in `results/`.")

    if page == "1. Overview":
        render_overview()
    elif page == "2. Validation vs test":
        render_validation_vs_test()
    elif page == "3. Forecasts":
        render_forecasts()
    elif page == "4. Explainability":
        render_explainability()
    elif page == "5. Data quality and limits":
        render_data_quality()


if __name__ == "__main__":
    main()
