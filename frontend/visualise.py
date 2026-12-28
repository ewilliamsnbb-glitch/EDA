import io
import math

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from backend.analysis.models import DatasetAnalysis


def _save_fig_to_bytes(fig: plt.Figure) -> bytes:
    """Save a matplotlib figure to PNG bytes for Streamlit display."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    buf.seek(0)
    plt.close(fig)
    return buf.read()


def plot_numeric_distributions(
    df: pd.DataFrame,
    analysis: DatasetAnalysis,
) -> dict[str, bytes]:
    """
    Return a dict mapping column name -> PNG bytes for each numeric column.
    Each chart is a histogram with mean and median reference lines.
    """
    charts: dict[str, bytes] = {}

    for col in analysis.numeric_summary.columns:
        series = df[col.name].dropna()

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(series, bins="auto", color="#4C72B0", edgecolor="white", alpha=0.85)
        ax.axvline(col.mean, color="#DD4444", linestyle="--", linewidth=1.5, label=f"Mean ({col.mean:.1f})")
        ax.axvline(col.median, color="#44AA44", linestyle="--", linewidth=1.5, label=f"Median ({col.median:.1f})")
        ax.set_title(col.name, fontsize=13, fontweight="bold")
        ax.set_xlabel("Value")
        ax.set_ylabel("Count")
        ax.legend(fontsize=9)
        fig.tight_layout()

        charts[col.name] = _save_fig_to_bytes(fig)

    return charts


def plot_correlation_heatmap(analysis: DatasetAnalysis) -> bytes | None:
    """
    Return PNG bytes for a Pearson correlation heatmap.
    Returns None if there are fewer than 2 numeric columns.
    """
    pairs = analysis.correlation_report.pairs
    if not pairs:
        return None

    # Reconstruct a square correlation matrix from the pair list
    col_names: list[str] = []
    for pair in pairs:
        if pair.col_a not in col_names:
            col_names.append(pair.col_a)
        if pair.col_b not in col_names:
            col_names.append(pair.col_b)

    matrix = pd.DataFrame(1.0, index=col_names, columns=col_names)
    for pair in pairs:
        matrix.loc[pair.col_a, pair.col_b] = pair.pearson
        matrix.loc[pair.col_b, pair.col_a] = pair.pearson

    fig, ax = plt.subplots(figsize=(max(5, len(col_names)), max(4, len(col_names) - 1)))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_title("Pearson Correlation Matrix", fontsize=13, fontweight="bold")
    fig.tight_layout()

    return _save_fig_to_bytes(fig)


def plot_missingness(analysis: DatasetAnalysis) -> bytes | None:
    """
    Return PNG bytes for a horizontal bar chart of null percentages.
    Returns None if no columns have nulls.
    """
    cols_with_nulls = analysis.missingness_report.columns_with_nulls
    if not cols_with_nulls:
        return None

    names = [c.name for c in cols_with_nulls]
    pcts = [c.null_pct for c in cols_with_nulls]

    fig, ax = plt.subplots(figsize=(7, max(2, len(names) * 0.6)))
    bars = ax.barh(names, pcts, color="#E07B54", edgecolor="white")
    ax.set_xlabel("Null %")
    ax.set_title("Missingness by Column", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 100)

    for bar, pct in zip(bars, pcts):
        ax.text(
            bar.get_width() + 1,
            bar.get_y() + bar.get_height() / 2,
            f"{pct}%",
            va="center",
            fontsize=9,
        )

    fig.tight_layout()
    return _save_fig_to_bytes(fig)
