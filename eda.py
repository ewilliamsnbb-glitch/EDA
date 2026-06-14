import pandas as pd

from models import ColumnProfile, SchemaProfile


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