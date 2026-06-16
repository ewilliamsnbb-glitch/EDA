import pandas as pd

from models import ColumnProfile, NumericColumnSummary, NumericSummary, SchemaProfile


def profile_schema(df: pd.DataFrame) -> SchemaProfile:
    """
    Return structured metadata describing a DataFrame's schema.

    For each column: name, dtype, non-null count, null count, null
    percentage, and number of unique values. Plus overall row and
    column counts.
    """
    n_rows = len(df)
    columns: list[ColumnProfile] = []

    for col_name in df.columns:
        series = df[col_name]
        null_count = int(series.isna().sum())
        non_null_count = int(series.notna().sum())
        null_pct = round(100 * null_count / n_rows, 2) if n_rows > 0 else 0.0

        columns.append(
            ColumnProfile(
                name=str(col_name),
                dtype=str(series.dtype),
                non_null_count=non_null_count,
                null_count=null_count,
                null_pct=null_pct,
                n_unique=int(series.nunique(dropna=True)),
            )
        )

    return SchemaProfile(
        n_rows=n_rows,
        n_columns=len(df.columns),
        columns=columns,
    )

def numeric_summary(df: pd.DataFrame) -> NumericSummary:
    """
    Compute summary statistics for each numeric column in the DataFrame.

    For each numeric column: count of non-null values, mean, median,
    standard deviation, min, max, 25th and 75th percentiles, and skew.
    Non-numeric columns are silently skipped. Columns with zero
    non-null values are also skipped (no meaningful statistics).
    """
    numeric_df = df.select_dtypes(include="number")

    columns: list[NumericColumnSummary] = []
    for col_name in numeric_df.columns:
        non_null = numeric_df[col_name].dropna()

        if len(non_null) == 0:
            continue  # nothing to summarise

        columns.append(
            NumericColumnSummary(
                name=str(col_name),
                count=int(len(non_null)),
                mean=float(non_null.mean()),
                median=float(non_null.median()),
                std=float(non_null.std()) if len(non_null) >= 2 else float("nan"),
                min=float(non_null.min()),
                q1=float(non_null.quantile(0.25)),
                q3=float(non_null.quantile(0.75)),
                max=float(non_null.max()),
                skew=float(non_null.skew()) if len(non_null) >= 3 else float("nan"),
            )
        )

    return NumericSummary(columns=columns)