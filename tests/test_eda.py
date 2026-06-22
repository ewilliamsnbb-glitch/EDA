import math

import pandas as pd
from pytest import approx

from eda import categorical_summary, detect_outliers, numeric_summary, profile_schema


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