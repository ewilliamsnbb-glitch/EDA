import pandas as pd
import streamlit as st

from backend.agent import diagnose_anomaly, run_agent
from backend.analysis.analyse import run_analysis
from frontend.visualise import (
    plot_correlation_heatmap,
    plot_missingness,
    plot_numeric_distributions,
)

st.set_page_config(
    page_title="EDA Agent",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 EDA Agent")
st.caption("Upload a CSV file and the agent will analyse it and surface the most important findings.")

# --- File upload ---
uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is None:
    st.info("Upload a CSV file to begin.")
    st.stop()

# --- Load data ---
try:
    df = pd.read_csv(uploaded_file)
except Exception as e:
    st.error(f"Could not read CSV: {e}")
    st.stop()

st.subheader("Data preview")
st.dataframe(df.head(20), use_container_width=True)
st.caption(f"{len(df)} rows × {len(df.columns)} columns")

# --- Run analysis ---
dataset_name = uploaded_file.name.replace(".csv", "")

with st.spinner("Running analysis..."):
    analysis = run_analysis(df, dataset_name=dataset_name)

with st.spinner("Running agent..."):
    try:
        insights = run_agent(analysis)
    except Exception as e:
        st.error(f"Agent error:{type(e).__name__} {e}")
        st.stop()
       





# --- Insights ---
st.subheader("🧠 Agent insights")

severity_colours = {"high": "🔴", "medium": "🟡", "low": "🟢"}

# Build a lookup of which columns have outliers for the diagnose button
outlier_columns = {
    col.name: col.outliers
    for col in analysis.outlier_report.columns
    if col.outlier_count > 0
}

if not insights:
    st.warning("The agent returned no insights for this dataset.")
    st.stop()

for i, insight in enumerate(insights):
    marker = severity_colours.get(insight.severity, "⚪")
    with st.expander(
        f"{marker} [{insight.severity.upper()}] {insight.finding[:80]}...",
        expanded=insight.severity == "high",
    ):
        st.write(insight.finding)
        st.write(f"**Columns involved:** {', '.join(insight.columns_involved)}")
        st.write(f"**Recommended action:** {insight.recommended_action}")

        # Check if any column in this insight has outliers
        diagnosable = [
            (col_name, outlier)
            for col_name in insight.columns_involved
            if col_name in outlier_columns
            for outlier in outlier_columns[col_name]
        ]

        if diagnosable:
            st.divider()
            st.caption("🔬 Anomaly diagnosis available")

            for col_name, outlier in diagnosable:
                button_key = f"diagnose_{i}_{col_name}_{outlier.row_index}"
                button_label = (
                    f"Diagnose {col_name} = {outlier.value} "
                    f"(row {outlier.row_index}, {outlier.side} outlier)"
                )
                diagnosis_key = f"diagnosis_{i}_{col_name}_{outlier.row_index}"

                if st.button(button_label, key=button_key):
                    with st.spinner("Diagnosing anomaly..."):
                        try:
                            diagnosis = diagnose_anomaly(
                                df, analysis, col_name, outlier.row_index
                            )
                            st.session_state[diagnosis_key] = diagnosis
                        except ValueError as e:
                            st.session_state[diagnosis_key] = str(e)

                # Render result if it exists in session state
                if diagnosis_key in st.session_state:
                    result = st.session_state.get(diagnosis_key)

                    if isinstance(result, str):
                        st.error(f"Diagnosis failed: {result}")
                    else:
                        cause_colours = {
                            "genuine_extreme": "🟠",
                            "data_error": "🔴",
                            "insufficient_context": "⚪",
                        }
                        confidence_colours = {
                            "high": "🟢",
                            "medium": "🟡",
                            "low": "🔴",
                        }
                        cause_marker = cause_colours.get(result.likely_cause, "⚪")
                        conf_marker = confidence_colours.get(result.confidence, "⚪")

                        st.markdown("**Diagnosis**")
                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.metric("Likely cause", f"{cause_marker} {result.likely_cause}")
                        with col_b:
                            st.metric("Confidence", f"{conf_marker} {result.confidence}")

                        st.write(result.explanation)

                        if result.supporting_evidence:
                            st.markdown("**Supporting evidence**")
                            for evidence in result.supporting_evidence:
                                st.write(f"- {evidence.observation}: **{evidence.value}**")

# --- Visualisations ---
st.subheader("📊 Visualisations")

tab1, tab2, tab3 = st.tabs(["Distributions", "Correlations", "Missingness"])

with tab1:
    charts = plot_numeric_distributions(df, analysis)
    if charts:
        cols = st.columns(2)
        for i, (col_name, png_bytes) in enumerate(charts.items()):
            with cols[i % 2]:
                st.image(png_bytes, caption=col_name, use_container_width=True)
    else:
        st.info("No numeric columns found.")

with tab2:
    heatmap = plot_correlation_heatmap(analysis)
    if heatmap:
        st.image(heatmap, use_container_width=True)
    else:
        st.info("Not enough numeric columns for a correlation heatmap.")

with tab3:
    missingness_chart = plot_missingness(analysis)
    if missingness_chart:
        st.image(missingness_chart, use_container_width=True)
    else:
        st.success("No missing values found in this dataset.")
