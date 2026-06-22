import json
import os

from dotenv import load_dotenv
from groq import Groq

from models import DatasetAnalysis, Insight


# ---------------------------------------------------------------------------
# Context builder
# ---------------------------------------------------------------------------

def build_context(analysis: DatasetAnalysis) -> str:
    """
    Distil a DatasetAnalysis into a compact, signal-rich context string
    for the LLM prompt. Includes only findings that are likely to be
    analytically meaningful — omits routine statistics the LLM doesn't
    need to generate useful insights.
    """
    lines: list[str] = []

    # Header
    lines.append(f"Dataset: {analysis.dataset_name}")
    lines.append(f"Shape: {analysis.n_rows} rows × {analysis.n_columns} columns")
    lines.append("")

    # Schema overview
    lines.append("=== Columns ===")
    schema_cols = analysis.schema_profile.columns[:30]  # limit to first 30 columns to keep context compact
    for col in schema_cols:
        null_note = f", {col.null_pct}% null" if col.null_count > 0 else ""
        lines.append(f"  {col.name}: {col.dtype} ({col.n_unique} unique{null_note})")
    if len(analysis.schema_profile.columns) > 30:
        lines.append(f"  ... and {len(analysis.schema_profile.columns) - 30} more columns")
    lines.append("")

    # Numeric distributions — only signal-bearing facts
    if analysis.numeric_summary.columns:
        lines.append("=== Numeric summaries ===")
        for col in analysis.numeric_summary.columns[:15]:  # limit to first 15 numeric columns to keep context compact
            skew_note = ""
            if abs(col.skew) > 1.0:
                direction = "right" if col.skew > 0 else "left"
                skew_note = f", strongly {direction}-skewed (skew={col.skew:.2f})"
            mean_median_gap = abs(col.mean - col.median)
            gap_note = ""
            if col.median != 0 and mean_median_gap / abs(col.median) > 0.3:
                gap_note = f", mean ({col.mean:.1f}) diverges from median ({col.median:.1f})"
            lines.append(
                f"  {col.name}: mean={col.mean:.2f}, median={col.median:.2f}, "
                f"std={col.std:.2f}, min={col.min:.2f}, max={col.max:.2f}"
                f"{skew_note}{gap_note}"
            )
        lines.append("")

    # Categorical columns — flag high-entropy (likely identifiers)
    if analysis.categorical_summary.columns:
        lines.append("=== Categorical summaries ===")
        for col in analysis.categorical_summary.columns[:10]:  # limit to first 10 categorical columns to keep context compact
            import math
            max_entropy = math.log2(col.n_unique) if col.n_unique > 1 else 0
            entropy_note = ""
            if max_entropy > 0 and col.entropy / max_entropy > 0.95:
                entropy_note = " [WARNING: near-maximum entropy, likely identifier or free text]"
            lines.append(
                f"  {col.name}: {col.n_unique} unique, "
                f"mode='{col.mode}' ({col.mode_pct}%), "
                f"entropy={col.entropy:.2f}{entropy_note}"
            )
        lines.append("")

    # Outliers — only columns with actual outliers
    outlier_cols = [c for c in analysis.outlier_report.columns if c.outlier_count > 0]
    if outlier_cols:
        lines.append("=== Outliers ===")
        for col in outlier_cols:
            shown = col.outliers[:3]
            for o in shown:
                lines.append(
                    f"  {col.name}: row {o.row_index} = {o.value} "
                    f"({o.side} outlier, bounds [{col.lower_bound:.1f}, {col.upper_bound:.1f}])"
                )
            if col.outlier_count > 3:
                lines.append(f"  ... and {col.outlier_count - 3} more outliers in {col.name}")
        lines.append("")

    # Correlations — only strong ones (|pearson| > 0.4)
    strong_pairs = [
        p for p in analysis.correlation_report.pairs if p.abs_pearson > 0.4
    ][:8]  # limit to top 8 strong pairs to keep context compact
    if strong_pairs:
        lines.append("=== Strong correlations ===")
        for pair in strong_pairs:
            gap = abs(pair.pearson - pair.spearman)
            gap_note = ""
            if gap > 0.2:
                gap_note = (
                    f" [NOTE: Pearson/Spearman gap={gap:.2f}, "
                    f"suggesting non-linearity or outlier influence]"
                )
            lines.append(
                f"  {pair.col_a} ↔ {pair.col_b}: "
                f"Pearson={pair.pearson}, Spearman={pair.spearman}{gap_note}"
            )
        lines.append("")

    # Missingness — only if there are nulls
    if analysis.missingness_report.columns_with_nulls:
        lines.append("=== Missingness ===")
        for col in analysis.missingness_report.columns_with_nulls:
            lines.append(f"  {col.name}: {col.null_count} nulls ({col.null_pct}%)")
        high_corr_pairs = [
            p for p in analysis.missingness_report.pair_correlations
            if p.null_correlation > 0.5
        ]
        if high_corr_pairs:
            lines.append("  Co-occurring nulls:")
            for pair in high_corr_pairs:
                lines.append(
                    f"    {pair.col_a} & {pair.col_b}: "
                    f"null together in {pair.both_null_count} rows "
                    f"(correlation={pair.null_correlation})"
                )
        lines.append("")

    result = "\n".join(lines)
    max_chars = 8000
    if len(result) > max_chars:
        result = result[:max_chars] + "\n\n[Context truncated due to dataset size]"

    return result  # <-- the existing return, now returning result instead of "\n".join(lines)

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a senior data analyst specialising in data quality and exploratory data analysis.

You will be given a structured EDA summary for a dataset. Your task is to identify the most important findings an analyst should investigate before using this data for modelling or reporting.

You must respond with ONLY a JSON array of insight objects. No prose, no markdown fences, no explanation outside the JSON.

Each insight object must have exactly these fields:
- "finding": a specific, concrete observation about the data (1-2 sentences)
- "severity": one of "high", "medium", or "low"
- "columns_involved": a JSON array of column name strings
- "recommended_action": a specific next step the analyst should take (1 sentence)

Severity guide:
- "high": data quality issue that would directly corrupt analysis (e.g. structural missingness, extreme outliers distorting statistics, spurious correlations from identifier columns)
- "medium": pattern worth investigating before modelling (e.g. skewed distributions, moderate correlations, high-entropy columns that may be identifiers)
- "low": informational finding that provides useful context (e.g. dominant categories, weak correlations)

Rules:
- Base every finding strictly on the provided summary. Do not invent statistics.
- Be specific: name the columns, cite the numbers from the summary.
- Produce between 3 and 7 insights, ordered from highest to lowest severity.
- Do not include generic EDA advice not grounded in this specific dataset."""


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

def run_agent(analysis: DatasetAnalysis) -> list[Insight]:
    """
    Run the EDA agent on a DatasetAnalysis and return a list of Insights.

    Builds a compact context from the analysis, sends it to Groq with
    the system prompt, parses and validates the JSON response via Pydantic,
    and returns typed Insight objects.

    Raises
    ------
    ValueError
        If the LLM response cannot be parsed as a list of Insight objects.
    """
    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set.")

    client = Groq(api_key=api_key)
    context = build_context(analysis)

    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": context},
        ],
        temperature=0.2,  # low temperature = more deterministic, fewer hallucinations
        max_tokens=1500,
    )

    raw = completion.choices[0].message.content.strip()

    # Strip markdown fences if the model added them despite instructions
    if raw.startswith("```"):
        lines = raw.split("\n")
        raw = "\n".join(
            line for line in lines
            if not line.startswith("```")
        )

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM returned invalid JSON: {e}\n\nRaw response:\n{raw}") from e

    try:
        insights = [Insight(**item) for item in parsed]
    except Exception as e:
        raise ValueError(f"LLM JSON did not match Insight schema: {e}") from e


    return insights