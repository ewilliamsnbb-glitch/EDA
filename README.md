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
uv run python -m streamlit run frontend/app.py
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
from backend.analysis.analyse import run_analysis

customers = pd.read_csv("examples/customers.csv")
report = run_analysis(customers, dataset_name="customers")
print(report.outlier_report)
```

The report covers column types, numeric distributions, category frequencies,
IQR outliers, Pearson and Spearman correlations, and missing values that occur
together. The analysis layer works independently of Streamlit and Groq.

## Code map

The [frontend](frontend/) runs in Streamlit and imports the Python
[backend](backend/) directly. Both use the same environment.

| Directory | Contents |
| --- | --- |
| [frontend/](frontend/) | [Streamlit app](frontend/app.py) and [charts](frontend/visualise.py) |
| [backend/analysis/](backend/analysis/) | [Report assembly](backend/analysis/analyse.py), [statistical functions](backend/analysis/eda.py) and [Pydantic models](backend/analysis/models.py) |
| [backend/](backend/) | [Groq integration](backend/agent.py) for insights and anomaly diagnosis |
| [examples/](examples/) | [Sample CSV](examples/customers.csv) and [diagnosis demo](examples/diagnosis.py) |
| [tests/](tests/) | Statistical and report assembly tests |
| [docs/](docs/) | Screenshots of the interface |

Run the standalone demo with `uv run python -m examples.diagnosis`.
It uses an in-memory dataset and sends a diagnosis request to Groq.

## Tests

```sh
uv run --locked python -m pytest -q
```

The tests use local data and require no API key.

## Roadmap

- Export findings as CSV
- Read Excel workbooks
- Package the app in a Docker image
