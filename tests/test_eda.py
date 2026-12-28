import math

import pandas as pd
from pytest import approx
from backend.analysis.analyse import run_analysis

from backend.analysis.eda import (
    categorical_summary,
    correlation_report,
    detect_outliers,
    missingness_report,
    numeric_summary,
    profile_schema,
)


def test_profile_schema_basic_shape() -> None:
    """profile_schema reports correct row and column counts."""
    df = pd.DataFrame(
        {
            "a": [1, 2, 3],
            "b": ["x", "y", "z"],
        }
    )

    profile = profile_schema(df)

    assert profile.n_rows == 3
    assert profile.n_columns == 2


def test_profile_schema_counts_nulls() -> None:
    """profile_schema correctly counts null and non-null values per column."""
    df = pd.DataFrame(
        {
            "with_nulls": [1.0, None, 3.0, None, 5.0],
            "complete": [1, 2, 3, 4, 5],
        }
    )

    profile = profile_schema(df)

    nulls_col = next(c for c in profile.columns if c.name == "with_nulls")
    assert nulls_col.null_count == 2
    assert nulls_col.non_null_count == 3
    assert nulls_col.null_pct == 40.0

    complete_col = next(c for c in profile.columns if c.name == "complete")
    assert complete_col.null_count == 0
    assert complete_col.non_null_count == 5
    assert complete_col.null_pct == 0.0


def test_profile_schema_unique_counts() -> None:
    """profile_schema counts unique values, excluding nulls."""
    df = pd.DataFrame(
        {
            "categorical": ["a", "a", "b", "b", "c"],
            "all_same": [1, 1, 1, 1, 1],
            "with_nulls": [1, 2, None, None, 5],
        }
    )

    profile = profile_schema(df)

    categorical = next(c for c in profile.columns if c.name == "categorical")
    assert categorical.n_unique == 3

    all_same = next(c for c in profile.columns if c.name == "all_same")
    assert all_same.n_unique == 1

    with_nulls = next(c for c in profile.columns if c.name == "with_nulls")
    assert with_nulls.n_unique == 3  # nulls don't count toward unique


def test_numeric_summary_basic_stats() -> None:
    """numeric_summary computes correct statistics for a known column."""
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5]})

    summary = numeric_summary(df)

    assert len(summary.columns) == 1
    col = summary.columns[0]
    assert col.name == "x"
    assert col.count == 5
    assert col.mean == 3.0
    assert col.median == 3.0
    assert col.min == 1.0
    assert col.max == 5.0
    assert col.q1 == 2.0
    assert col.q3 == 4.0


def test_numeric_summary_skips_non_numeric() -> None:
    """numeric_summary filters out string/categorical columns."""
    df = pd.DataFrame(
        {
            "numeric": [1, 2, 3],
            "string": ["a", "b", "c"],
            "another_string": ["x", "y", "z"],
        }
    )

    summary = numeric_summary(df)

    assert len(summary.columns) == 1
    assert summary.columns[0].name == "numeric"


def test_numeric_summary_excludes_nulls_from_stats() -> None:
    """numeric_summary computes statistics on non-null values only."""
    df = pd.DataFrame({"with_nulls": [1.0, 2.0, None, 4.0, None]})

    summary = numeric_summary(df)

    col = summary.columns[0]
    assert col.count == 3  # only the three non-null values
    assert col.mean == approx(7 / 3)  # (1 + 2 + 4) / 3
    assert col.min == 1.0
    assert col.max == 4.0 


def test_categorical_summary_basic() -> None:
    """Basic counts, mode, and top-values for a known column."""
    df = pd.DataFrame({"colour": ["red", "red", "red", "blue", "green"]})

    summary = categorical_summary(df)

    assert len(summary.columns) == 1
    col = summary.columns[0]
    assert col.name == "colour"
    assert col.count == 5
    assert col.n_unique == 3
    assert col.mode == "red"
    assert col.mode_count == 3
    assert col.mode_pct == 60.0
    # top_values must be sorted by count descending
    assert col.top_values[0].value == "red"
    assert col.top_values[0].count == 3


def test_categorical_summary_skips_numeric() -> None:
    """Numeric columns are excluded from categorical_summary."""
    df = pd.DataFrame(
        {
            "category": ["a", "b", "a"],
            "number": [1, 2, 3],
        }
    )

    summary = categorical_summary(df)

    assert len(summary.columns) == 1
    assert summary.columns[0].name == "category"


def test_categorical_summary_entropy_bounds() -> None:
    """Entropy is 0 when all values are the same, log2(n) when all distinct."""
    df = pd.DataFrame(
        {
            "all_same": ["a", "a", "a", "a"],
            "all_distinct": ["a", "b", "c", "d"],
        }
    )

    summary = categorical_summary(df)

    same = next(c for c in summary.columns if c.name == "all_same")
    assert same.entropy == 0.0  # zero diversity

    distinct = next(c for c in summary.columns if c.name == "all_distinct")
    assert distinct.entropy == approx(math.log2(4))  # max diversity for 4 values


def test_detect_outliers_finds_high_and_low() -> None:
    """detect_outliers correctly identifies both high and low outliers."""
    # Cluster of values between 10-20, plus one clear low and one clear high outlier
    df = pd.DataFrame(
        {"values": [10, 12, 13, 14, 15, 16, 17, 18, 19, 20, -50, 100]}
    )

    report = detect_outliers(df)

    assert len(report.columns) == 1
    col = report.columns[0]
    assert col.outlier_count == 2

    low_outlier = next(o for o in col.outliers if o.side == "low")
    high_outlier = next(o for o in col.outliers if o.side == "high")

    assert low_outlier.value == -50.0
    assert high_outlier.value == 100.0


def test_detect_outliers_skips_non_numeric() -> None:
    """detect_outliers ignores non-numeric columns."""
    df = pd.DataFrame(
        {
            "numbers": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "labels": ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"],
        }
    )

    report = detect_outliers(df)

    assert len(report.columns) == 1
    assert report.columns[0].name == "numbers"


def test_detect_outliers_respects_iqr_factor() -> None:
    """A larger iqr_factor produces fewer outliers (more conservative)."""
    # Values clustered tightly, with one mild outlier at 50
    df = pd.DataFrame(
        {"values": [10, 12, 14, 16, 18, 20, 22, 24, 26, 50]}
    )

    default_report = detect_outliers(df)
    conservative_report = detect_outliers(df, iqr_factor=3.0)

    # Default factor (1.5) catches the 50; factor of 3.0 doesn't
    assert default_report.columns[0].outlier_count >= 1
    assert conservative_report.columns[0].outlier_count < default_report.columns[0].outlier_count


def test_correlation_report_perfect_positive() -> None:
    """Two perfectly correlated columns produce Pearson and Spearman of 1.0."""
    df = pd.DataFrame(
        {
            "x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "y": [2, 4, 6, 8, 10, 12, 14, 16, 18, 20],  # y = 2x exactly
        }
    )

    report = correlation_report(df)

    assert len(report.pairs) == 1
    pair = report.pairs[0]
    assert pair.pearson == approx(1.0)
    assert pair.spearman == approx(1.0)


def test_correlation_report_sorted_by_strength() -> None:
    """Pairs are returned sorted by absolute Pearson descending."""
    df = pd.DataFrame(
        {
            "a": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "b": [2, 4, 6, 8, 10, 12, 14, 16, 18, 20],   # perfect correlation with a
            "c": [10, 9, 8, 7, 6, 5, 4, 3, 2, 1],         # perfect negative with a
            "d": [1, 5, 2, 8, 3, 7, 4, 6, 9, 2],          # weak correlation
        }
    )

    report = correlation_report(df)

    # First pair must have the highest abs_pearson
    for pair in report.pairs[1:]:
        assert report.pairs[0].abs_pearson >= pair.abs_pearson


def test_correlation_report_skips_non_numeric() -> None:
    """Non-numeric columns are excluded from correlation analysis."""
    df = pd.DataFrame(
        {
            "x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "y": [2, 4, 6, 8, 10, 12, 14, 16, 18, 20],
            "label": ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"],
        }
    )

    report = correlation_report(df)

    column_names_in_report = set()
    for pair in report.pairs:
        column_names_in_report.add(pair.col_a)
        column_names_in_report.add(pair.col_b)

    assert "label" not in column_names_in_report


def test_missingness_report_identifies_null_columns() -> None:
    """Only columns with nulls appear in columns_with_nulls."""
    df = pd.DataFrame(
        {
            "complete": [1, 2, 3, 4, 5],
            "has_nulls": [1, None, 3, None, 5],
            "also_complete": ["a", "b", "c", "d", "e"],
        }
    )

    report = missingness_report(df)

    names = [c.name for c in report.columns_with_nulls]
    assert "has_nulls" in names
    assert "complete" not in names
    assert "also_complete" not in names
    assert report.columns_with_nulls[0].null_count == 2
    assert report.columns_with_nulls[0].null_pct == 40.0


def test_missingness_report_perfect_null_correlation() -> None:
    """Columns that are always null together have null_correlation of 1.0."""
    df = pd.DataFrame(
        {
            "a": [1.0, None, 3.0, None, 5.0],
            "b": [10.0, None, 30.0, None, 50.0],  # null in exactly same rows as a
        }
    )

    report = missingness_report(df)

    assert len(report.pair_correlations) == 1
    pair = report.pair_correlations[0]
    assert pair.both_null_count == 2
    assert pair.null_correlation == approx(1.0)


def test_missingness_report_no_nulls_returns_empty() -> None:
    """A DataFrame with no nulls returns empty lists."""
    df = pd.DataFrame(
        {
            "x": [1, 2, 3, 4, 5],
            "y": [10, 20, 30, 40, 50],
        }
    )

    report = missingness_report(df)

    assert report.columns_with_nulls == []
    assert report.pair_correlations == []


def test_run_analysis_assembles_all_primitives() -> None:
    """run_analysis returns a DatasetAnalysis with all six primitive results."""
    df = pd.DataFrame(
        {
            "value": [1.0, 2.0, 3.0, 4.0, 5.0],
            "category": ["a", "b", "a", "b", "a"],
        }
    )

    analysis = run_analysis(df, dataset_name="test dataset")

    assert analysis.dataset_name == "test dataset"
    assert analysis.n_rows == 5
    assert analysis.n_columns == 2
    assert analysis.schema_profile.n_rows == 5
    assert len(analysis.numeric_summary.columns) == 1
    assert len(analysis.categorical_summary.columns) == 1
    assert analysis.outlier_report is not None
    assert analysis.correlation_report is not None
    assert analysis.missingness_report is not None


def test_run_analysis_timestamp_is_set() -> None:
    """run_analysis sets a non-empty ISO timestamp on analysed_at."""
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5]})

    analysis = run_analysis(df)

    assert analysis.analysed_at != ""
    # ISO 8601 timestamps contain a 'T' separating date and time
    assert "T" in analysis.analysed_at
    # UTC offset marker present
    assert "+" in analysis.analysed_at or "Z" in analysis.analysed_at
