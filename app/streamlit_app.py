"""Streamlit client for the RetailGrowth Intelligence FastAPI service."""
from __future__ import annotations

import os
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="RetailGrowth Intelligence",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)
API_URL = os.getenv("RETAILGROWTH_API_URL", "https://retailgrowth-intelligence-fastapi.onrender.com").rstrip("/")
TIMEOUT = (5, 45)
RETRY = Retry(
    total=2,
    connect=2,
    read=1,
    status=2,
    backoff_factor=0.8,
    status_forcelist=(429, 502, 503, 504),
    allowed_methods=frozenset({"GET"}),
    respect_retry_after_header=True,
)
SESSION = requests.Session()
SESSION.mount("https://", HTTPAdapter(max_retries=RETRY))
SESSION.mount("http://", HTTPAdapter(max_retries=RETRY))


@st.cache_data(ttl=120, show_spinner=False)
def api_get(path: str, params: dict | None = None):
    """Fetch dashboard data with bounded timeouts and safe GET-only retries."""
    response = SESSION.get(f"{API_URL}{path}", params=params, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def show_api_error(exc: Exception) -> None:
    st.error("The analytics API could not be reached.")
    st.caption(f"Connection detail: {type(exc).__name__}: {exc}")
    st.info("Check the FastAPI service health and retry. If this persists, inspect the Render deploy and application logs.")



def render_structured(data, title: str | None = None) -> None:
    """Render nested API dictionaries/lists as readable tables, never raw JSON."""
    if title:
        st.markdown(f"**{title}**")
    if data is None:
        st.caption("No data available.")
        return
    if isinstance(data, dict):
        scalar_rows, nested = [], []
        for key, value in data.items():
            if isinstance(value, dict):
                for child_key, child_value in value.items():
                    if isinstance(child_value, (dict, list)):
                        nested.append((f"{key} · {child_key}", child_value))
                    else:
                        scalar_rows.append({"Metric": f"{key.replace('_', ' ').title()} · {child_key.replace('_', ' ').title()}", "Value": child_value})
            elif isinstance(value, list):
                nested.append((key.replace("_", " ").title(), value))
            else:
                scalar_rows.append({"Metric": key.replace("_", " ").title(), "Value": value})
        if scalar_rows:
            st.dataframe(pd.DataFrame(scalar_rows), use_container_width=True, hide_index=True)
        for label, value in nested:
            st.markdown(f"**{label}**")
            if isinstance(value, list):
                frame = pd.DataFrame(value) if value and all(isinstance(item, dict) for item in value) else None
                if frame is not None and not frame.empty:
                    st.dataframe(frame, use_container_width=True, hide_index=True)
                elif value:
                    st.write(value)
                else:
                    st.caption("No records.")
            else:
                render_structured(value)
    elif isinstance(data, list):
        frame = pd.DataFrame(data) if data and all(isinstance(item, dict) for item in data) else None
        if frame is not None and not frame.empty:
            st.dataframe(frame, use_container_width=True, hide_index=True)
        else:
            st.write(data)
    else:
        st.write(data)


def metric_summary_frame(summary: dict) -> pd.DataFrame:
    rows = []
    for model, metrics in (summary or {}).items():
        row = {"Model": model}
        for metric, values in metrics.items():
            row[f"{metric} mean"] = values.get("mean", values.get("mean_across_origins"))
            row[f"{metric} SD"] = values.get("std", values.get("std_across_origins"))
            if "origins" in values:
                row[f"{metric} folds"] = values["origins"]
            elif "folds" in values:
                row[f"{metric} folds"] = values["folds"]
            interval = values.get("mean_95pct_t_interval") or values.get("descriptive_95pct_t_interval")
            if interval:
                row[f"{metric} 95% t interval"] = f"[{interval[0]:.4f}, {interval[1]:.4f}]"
        rows.append(row)
    return pd.DataFrame(rows)


def render_temporal_report(report: dict, heading: str) -> None:
    if not report or report.get("status") == "not_available":
        st.info(f"{heading} has not been published to storage yet.")
        return
    summary = report.get("uncertainty_across_origins") or report.get("summary_across_origins") or {}
    table = metric_summary_frame(summary)
    if not table.empty:
        st.dataframe(table, use_container_width=True, hide_index=True)
    folds = report.get("folds", [])
    fold_rows = []
    for fold in folds:
        model_results = fold.get("models") or fold.get("metrics") or {}
        for model, metrics in model_results.items():
            if not isinstance(metrics, dict) or "average_precision" not in metrics:
                continue
            fold_rows.append({
                "Test cutoff": fold.get("test_cutoff", fold.get("cutoff")),
                "Model": model,
                "Train rows": fold.get("train_rows"),
                "Test rows": fold.get("test_rows"),
                "Test prevalence": metrics.get("test_prevalence", metrics.get("prevalence", fold.get("test_prevalence"))),
                "Average precision": metrics.get("average_precision"),
                "AP lift vs prevalence": metrics.get("average_precision_lift_vs_prevalence"),
                "ROC-AUC": metrics.get("roc_auc"),
                "Brier score": metrics.get("brier_score"),
                "Brier skill vs prevalence": metrics.get("brier_skill_vs_prevalence"),
                "Expected calibration error": metrics.get("expected_calibration_error", metrics.get("ece_10_equal_width_bins")),
                "Calibration": metrics.get("calibration_status", "probability model"),
            })
    if fold_rows:
        st.markdown("**Fold-by-fold results**")
        st.dataframe(pd.DataFrame(fold_rows), use_container_width=True, hide_index=True)
    with st.expander(f"Technical details · {heading}"):
        st.json(report)


st.title("RetailGrowth Intelligence")
st.caption("Customer growth · repeat purchase · retention · product intelligence")
try:
    overview = api_get("/api/v1/overview")
except Exception as exc:
    show_api_error(exc)
    st.stop()

eda = overview["eda"]
quality = overview.get("quality", {})
st.sidebar.markdown("### RetailGrowth")
st.sidebar.caption("UCI Online Retail II · 2009–2011")
st.sidebar.markdown(f"**API:** `{API_URL}`")
page = st.sidebar.radio(
    "Workspace",
    ["Executive overview", "Customer intelligence", "Retention & CLV", "Models & monitoring", "Data quality"],
)
st.sidebar.caption("Research and decision-support analytics. Not a causal attribution system.")

if page == "Executive overview":
    st.subheader("Business overview")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Sales transactions", f"{eda.get('rows', 0):,}")
    k2.metric("Identified customers", f"{eda.get('customers', 0):,}")
    k3.metric("Invoices", f"{eda.get('invoices', 0):,}")
    k4.metric("Countries", f"{eda.get('countries', 0):,}")
    st.info(overview.get("sales_value_note", "Currency is not verified."))
    try:
        trends = api_get("/api/v1/trends")
        trend_df = pd.DataFrame(trends["data"])
        if not trend_df.empty:
            countries = trends["countries"]
            selected = st.selectbox("Market", countries, index=0)
            view = trend_df.loc[trend_df["Country"] == selected]
            st.plotly_chart(
                px.line(view, x="year_month", y="invoices", markers=True,
                        title=f"Monthly invoice activity · {selected}"),
                use_container_width=True,
            )
            st.plotly_chart(
                px.line(view, x="year_month", y="customers", markers=True,
                        title=f"Monthly active customers · {selected}"),
                use_container_width=True,
            )
    except Exception as exc:
        st.warning(f"Trend data unavailable: {exc}")
    profiles = pd.DataFrame(overview.get("segment_profiles", []))
    if not profiles.empty:
        st.subheader("Customer segment profiles")
        st.dataframe(profiles, use_container_width=True, hide_index=True)
    countries = pd.DataFrame(overview.get("country_summary", []))
    if not countries.empty:
        st.subheader("Market activity")
        st.caption("Sales values are shown in source units and must not be compared across countries.")
        st.dataframe(countries.sort_values("invoices", ascending=False), use_container_width=True, hide_index=True)

elif page == "Customer intelligence":
    st.subheader("Customer explorer")
    c1, c2 = st.columns([2, 1])
    query = c1.text_input("Customer ID contains", placeholder="Search by customer ID")
    country = c2.text_input("Country filter", placeholder="Optional country name")
    segment = st.selectbox("Segment", ["All"] + [str(i) for i in range(5)] + ["-1"])
    params = {"limit": 200}
    if query:
        params["q"] = query
    if country:
        params["country"] = country
    if segment != "All":
        params["segment_id"] = int(segment)
    try:
        result = api_get("/api/v1/customers", params)
        customers = pd.DataFrame(result["data"])
        st.caption(f"{result['total']:,} matching customers · showing up to 200")
        if not customers.empty:
            st.dataframe(customers, use_container_width=True, hide_index=True)
            ids = customers["Customer ID"].astype(str).tolist()
            selected_id = st.selectbox("Inspect customer", ids)
            detail = api_get(f"/api/v1/customers/{selected_id}")["customer"]
            render_structured(detail, "Customer profile")
        else:
            st.info("No customers match these filters.")
    except Exception as exc:
        show_api_error(exc)

elif page == "Retention & CLV":
    st.subheader("Customer retention and value diagnostics")
    left, right = st.columns(2)
    try:
        clv = api_get("/api/v1/clv")
        with left:
            st.markdown("#### BG/NBD purchase-frequency model")
            st.metric("Holdout MAE", f"{clv['holdout_purchase_day_mae']:.3f}"
                      if clv.get("holdout_purchase_day_mae") is not None else "N/A")
            st.metric("Customers scored", f"{clv.get('holdout_customers_scored', 0):,}")
            render_structured(clv, "Purchase-frequency diagnostics")
    except Exception as exc:
        with left:
            st.warning(f"CLV diagnostics unavailable: {exc}")
    try:
        survival = api_get("/api/v1/survival")
        with right:
            st.markdown("#### Purchase-active survival")
            render_structured(survival["diagnostics"], "Survival diagnostics")
        curve = pd.DataFrame(survival["curve"])
        if not curve.empty:
            st.plotly_chart(
                px.line(curve, x="duration_days", y="survival_probability",
                        title="Kaplan–Meier purchase-active survival"),
                use_container_width=True,
            )
    except Exception as exc:
        with right:
            st.warning(f"Survival output unavailable: {exc}")
    try:
        cohorts = api_get("/api/v1/cohorts")
        st.markdown("#### Cohort retention")
        render_structured(cohorts["summary"], "Cohort summary")
        cohort_df = pd.DataFrame(cohorts["retention"])
        if not cohort_df.empty:
            st.plotly_chart(
                px.line(cohort_df, x="cohort_age_month", y="retention", color="cohort_month",
                        title="Observed retention by cohort age"),
                use_container_width=True,
            )
    except Exception as exc:
        st.warning(f"Cohort data unavailable: {exc}")
    st.caption("BG/NBD predicts purchase occasions, not revenue or profit. Monetary estimates are not currency-normalised.")

elif page == "Models & monitoring":
    st.subheader("Predictive performance")
    try:
        models = api_get("/api/v1/models")
        st.markdown("#### Rolling temporal evaluation")
        render_temporal_report(models.get("rolling_backtest", {}), "Rolling temporal evaluation")
        st.markdown("#### Boosted model benchmarks")
        render_temporal_report(models.get("boosted_models", {}), "Boosted model benchmarks")

        validation = models.get("model_validation", {})
        st.markdown("#### Decision-focused model validation")
        if validation and validation.get("status") != "not_available":
            summary = metric_summary_frame(validation.get("summary_across_origins", {}))
            if not summary.empty:
                st.dataframe(summary, use_container_width=True, hide_index=True)
            selection = validation.get("model_selection", {})
            if selection:
                st.info(
                    f"Review status: {selection.get('status', 'not assessed')} · "
                    f"Candidate: {selection.get('selected_candidate') or 'None'}"
                )
            paired = validation.get("paired_average_precision_differences", {})
            if paired:
                paired_rows = []
                for candidate, comparisons in paired.items():
                    for comparator, values in comparisons.items():
                        paired_rows.append({
                            "Candidate": candidate, "Comparator / metric": comparator,
                            "Mean difference": values.get("mean_difference"),
                            "SD": values.get("std_difference"),
                            "Origins": values.get("origins"),
                        })
                st.dataframe(pd.DataFrame(paired_rows), use_container_width=True, hide_index=True)
            capacity_rows = []
            for fold in validation.get("folds", []):
                for model, metrics in fold.get("metrics", {}).items():
                    for capacity, values in metrics.get("intervention_capacity", {}).items():
                        capacity_rows.append({
                            "Cutoff": fold.get("cutoff"), "Model": model, "Capacity": capacity,
                            "Precision": values.get("precision"), "Recall": values.get("recall"),
                            "Lift": values.get("lift_over_prevalence"),
                        })
            if capacity_rows:
                st.markdown("**Intervention capacity sensitivity**")
                st.dataframe(pd.DataFrame(capacity_rows), use_container_width=True, hide_index=True)
            with st.expander("Full model-validation diagnostics"):
                render_structured(validation)
        else:
            st.info("The enhanced validation report will appear after the latest analytics pipeline finishes and syncs its outputs.")
    except Exception as exc:
        st.warning(f"Model reports unavailable: {exc}")

    try:
        monitor = api_get("/api/v1/monitoring")
        st.markdown("#### Data and feature monitoring")
        quality_monitor = monitor.get("data_quality", {})
        if quality_monitor:
            cols = st.columns(4)
            cols[0].metric("Clean rows", f"{quality_monitor.get('rows', 0):,}")
            cols[1].metric("Missing customer ID", f"{quality_monitor.get('missing_customer_id_rate', 0):.1%}")
            cols[2].metric("Duplicate rate", f"{quality_monitor.get('duplicate_rate', 0):.2%}")
            cols[3].metric("Non-positive quantity", f"{quality_monitor.get('nonpositive_quantity_rate', 0):.2%}")
        drift = monitor.get("feature_drift", {})
        if drift:
            drift_rows = []
            for feature, values in drift.items():
                drift_rows.append({
                    "Feature": feature, "PSI": values.get("psi"),
                    "Alert": values.get("screening_band", "not specified"),
                    "Reference median (days)": values.get("reference_median_days"),
                    "Current median (days)": values.get("current_median_days"),
                    "Interpretation": values.get("interpretation", ""),
                })
            drift_df = pd.DataFrame(drift_rows)
            st.dataframe(drift_df, use_container_width=True, hide_index=True)
            if "psi" in drift_df:
                st.plotly_chart(
                    px.bar(drift_df, x="Feature", y="PSI", title="Feature population stability index (PSI)"),
                    use_container_width=True,
                )
        guidance = monitor.get("recency_drift_guidance", {})
        if guidance:
            st.markdown("**How to interpret drift**")
            st.caption("PSI is a screening alert, not proof of churn or model-performance decay.")
            st.write(guidance.get("business_implications", []))
        with st.expander("Raw monitoring diagnostics"):
            render_structured(monitor)
    except Exception as exc:
        st.warning(f"Monitoring report unavailable: {exc}")
    st.warning("Temporal validation is observational. Model performance does not establish causal campaign impact.")

elif page == "Data quality":
    st.subheader("Source and processing quality")
    render_structured(quality, "Data-quality audit")
    try:
        metadata = api_get("/api/v1/metadata")
        st.markdown("#### Definitions and safeguards")
        render_structured(metadata, "Definitions and safeguards")
    except Exception as exc:
        st.warning(f"Metadata unavailable: {exc}")

st.divider()
st.caption("RetailGrowth Intelligence · Portfolio research application · UCI Online Retail II")
