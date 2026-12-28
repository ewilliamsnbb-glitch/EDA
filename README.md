# EDA Agent

Explore a CSV in Streamlit, spot unusual values and investigate a specific row.
Pandas computes the statistics locally. Groq generates ranked findings and
on-demand explanations using Llama 3.3 70B.

[Quick start](#quick-start) · [Local analysis](#local-analysis) · [Code map](#code-map) · [Tests](#tests)

![Streamlit dashboard with the uploaded data and ranked findings](docs/screenshot.png)

## Quick start

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Run these commands from the repository root.

```sh
uv sync --locked
uv run streamlit run app.py
```

Before uploading a CSV, copy [.env.example](.env.example) to `.env` and set
`GROQ_API_KEY` to your [Groq API key](https://console.groq.com/).
Open [localhost:8501](http://localhost:8501) and try
[examples/customers.csv](examples/customers.csv).

1. Review the data preview and the findings ranked by severity.
2. Check the distributions, correlation heatmap and missing values.
3. Select a flagged outlier to request a diagnosis with evidence from its row.

**Data handling.** Uploading a file triggers a Groq request. Analysis summaries
can contain values from your dataset, and a diagnosis can include row details.
Use data you have permission to share. Keep private datasets in the ignored
`datasets/` folder.

<details>
<summary>Example anomaly diagnosis</summary>

![Diagnosis of an unusual value with evidence from its row](docs/diagnosis_screenshot.png)

</details>

## Local analysis

To inspect the example without an API key, start `uv run python` at the
repository root and run the following snippet.

```python
import pandas as pd
from eda_agent.analyse import run_analysis

customers = pd.read_csv("examples/customers.csv")
report = run_analysis(customers, dataset_name="customers")
print(report.outlier_report)
```

The report covers column types, numeric distributions, category frequencies,
IQR outliers, Pearson and Spearman correlations, and missing values that occur
together. The analysis layer works independently of Streamlit and Groq.

## Code map

| Path | Purpose |
| --- | --- |
| [app.py](app.py) | Streamlit entry point |
| [eda_agent/analyse.py](eda_agent/analyse.py) | Assembles a typed report from the six [analysis functions](eda_agent/eda.py) |
| [eda_agent/models.py](eda_agent/models.py) | Pydantic contracts for statistics, insights and diagnoses |
| [eda_agent/agent.py](eda_agent/agent.py) | Builds model context and validates responses |
| [eda_agent/visualise.py](eda_agent/visualise.py) | Matplotlib and Seaborn charts |
| [main.py](main.py) | Standalone diagnosis demo using an in-memory example and Groq |
| [tests/](tests/) | Statistical and report assembly tests |

## Tests

```sh
uv run --locked python -m pytest -q
```

The tests use local data and require no API key.

## Roadmap

- Export findings as CSV
- Read Excel workbooks
- Package the app in a Docker image
