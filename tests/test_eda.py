import pandas as pd

from eda import profile_schema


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