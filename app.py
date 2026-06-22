import pandas as pd
import streamlit as st

from agent import run_agent
from analyse import run_analysis
from visualise import (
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
    except ValueError as e:
        st.error(f"Agent error: {e}")
        st.stop()

# --- Insights ---
st.subheader("🧠 Agent insights")

severity_colours = {"high": "🔴", "medium": "🟡", "low": "🟢"}

for insight in insights:
    marker = severity_colours.get(insight.severity, "⚪")
    with st.expander(
        f"{marker} [{insight.severity.upper()}] {insight.finding[:80]}...",
        expanded=insight.severity == "high",
    ):
        st.write(insight.finding)
        st.write(f"**Columns involved:** {', '.join(insight.columns_involved)}")
        st.write(f"**Recommended action:** {insight.recommended_action}")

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