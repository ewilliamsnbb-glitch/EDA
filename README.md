# EDA Agent

An agentic exploratory data analysis tool that analyses any CSV dataset 
and surfaces the most important data quality findings using a local LLM.

Upload a CSV → get severity-ranked insights, distribution charts, a 
correlation heatmap, and a missingness analysis — in seconds.

![EDA Agent UI](docs/screenshot.png)
![Anomaly Diagnosis](docs/diagnosis_screenshot.png)

## What it does

1. **Analyses your data** across six dimensions: schema and types, 
   numeric distributions, categorical frequency, outliers (IQR rule), 
   pairwise correlations (Pearson + Spearman), and null co-occurrence patterns.

2. **Runs an LLM agent** (Llama 3.3 70B via Groq) that reads the analysis 
   summary and returns structured, severity-ranked insights — specific findings 
   grounded in your data, not generic EDA advice.

3. **Visualises the results** with distribution histograms (mean/median 
   reference lines), a Pearson correlation heatmap, and a missingness bar chart.

4. **Diagnoses specific anomalies** on demand — click any flagged outlier 
   to trigger a focused LLM diagnosis that explains why the value is unusual, 
   classifies the likely cause (data error vs genuine extreme value), and 
   provides supporting evidence from the same row.

## Stack

| Layer | Tool |
|---|---|
| UI | Streamlit |
| LLM | Llama 3.3 70B via Groq API |
| Analysis | pandas, scipy |
| Data contracts | Pydantic v2 |
| Visualisation | matplotlib, seaborn |
| Dependency management | uv |
| Testing | pytest (20 tests) |

## Project structure

eda-agent/

├── models.py       # Pydantic data contracts for all analysis outputs

├── eda.py          # Six analysis primitives

├── analyse.py      # Orchestrator — runs all primitives, returns DatasetAnalysis

├── agent.py        # LLM agent — builds context, calls Groq, parses Insights

├── visualise.py    # Chart generation (histograms, heatmap, missingness)

├── app.py          # Streamlit UI

└── tests/

└── test_eda.py # 20 pytest tests covering all primitives

## Getting started

**Prerequisites:** Python 3.12+, a free [Groq API key](https://console.groq.com)

```bash
# Install uv if you don't have it
pip install uv

# Clone and install dependencies
git clone https://github.com/ewilliamsnbb-glitch/EDA.git
cd EDA
uv sync

# Add your Groq API key
echo "GROQ_API_KEY=your_key_here" > .env

# Run the app
uv run streamlit run app.py
```

Then open `http://localhost:8501` and upload any CSV file.

## Running tests

```bash
uv run pytest -v
```

## Architecture

The project is structured in three layers:

**Analysis layer** (`eda.py`, `models.py`) — pure Python functions that compute 
structured statistics from a DataFrame. Each function returns a typed Pydantic 
model. No LLM involved. Independently testable.

**Agent layer** (`agent.py`) — takes the assembled `DatasetAnalysis` object, 
distils it into a compact context string, and sends it to the LLM with a 
carefully designed system prompt. Parses and validates the structured JSON 
response via Pydantic.

**UI layer** (`app.py`, `visualise.py`) — Streamlit front-end that wires the 
analysis and agent layers together, renders the insights in expandable cards 
by severity, and displays the visualisation charts.

The separation means the analysis layer can be used independently of the agent 
(e.g. as a data pipeline quality-check component), and the agent layer can be 
pointed at different LLM providers by changing ~5 lines in `agent.py`.

## Roadmap

- [x] Anomaly diagnosis mode — explain why a specific row or value is anomalous
- [ ] CSV download of insights
- [ ] Support for Excel files (.xlsx)
- [ ] Deployable Docker image

![Anomaly Diagnosis](docs/diagnosis_screenshot.png)