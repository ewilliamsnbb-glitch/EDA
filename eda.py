import pandas as pd
import math

from itertools import combinations

from models import (
    CategoricalColumnSummary,
    CategoricalSummary,
    ColumnCorrelation,
    ColumnProfile,
    CorrelationReport,
    NumericColumnSummary,
    NumericSummary,
    Outlier,
    OutlierColumnReport,
    OutlierReport,
    SchemaProfile,
    ValueCount,
)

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


def categorical_summary(df: pd.DataFrame, top_n: int = 5) -> CategoricalSummary:
    """
    Compute summary statistics for each non-numeric column in the DataFrame.

    For each column: count of non-null values, number of unique values,
    mode (most common value) and its share, top N most common values
    with their counts and percentages, and Shannon entropy in bits.
    Numeric columns are silently skipped.
    """
    cat_df = df.select_dtypes(exclude="number")

    columns: list[CategoricalColumnSummary] = []
    for col_name in cat_df.columns:
        non_null = cat_df[col_name].dropna()
        total = int(len(non_null))

        if total == 0:
            continue  # nothing to summarise

        counts = non_null.value_counts()  # Series of value -> frequency, sorted descending

        # Top N most common values, with counts and percentages
        top_values = [
            ValueCount(
                value=str(value),
                count=int(count),
                pct=round(100 * count / total, 2),
            )
            for value, count in counts.head(top_n).items()
        ]

        # Mode = the first entry in counts (highest frequency)
        mode_value = str(counts.index[0])
        mode_count = int(counts.iloc[0])
        mode_pct = round(100 * mode_count / total, 2)

        # Shannon entropy in bits: -sum(p_i * log2(p_i))
        probabilities = [count / total for count in counts]
        entropy = -sum(p * math.log2(p) for p in probabilities if p > 0)

        columns.append(
            CategoricalColumnSummary(
                name=str(col_name),
                count=total,
                n_unique=int(non_null.nunique()),
                mode=mode_value,
                mode_count=mode_count,
                mode_pct=mode_pct,
                top_values=top_values,
                entropy=entropy,
            )
        )

    return CategoricalSummary(columns=columns)


def detect_outliers(df: pd.DataFrame, iqr_factor: float = 1.5) -> OutlierReport:
    """
    Detect outliers in numeric columns using the IQR (Tukey) rule.

    For each numeric column, computes Q1 - factor*IQR and Q3 + factor*IQR
    as the lower and upper bounds. Any value outside these bounds is
    flagged as an outlier. Default factor is 1.5 (Tukey's classical fence);
    3.0 is sometimes used for "far outliers" only.

    Columns with fewer than 4 non-null values are skipped — quartiles
    aren't meaningful on tiny samples.
    """
    numeric_df = df.select_dtypes(include="number")

    columns: list[OutlierColumnReport] = []
    for col_name in numeric_df.columns:
        series = numeric_df[col_name]
        non_null = series.dropna()

        if len(non_null) < 4:
            continue

        q1 = float(non_null.quantile(0.25))
        q3 = float(non_null.quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - iqr_factor * iqr
        upper_bound = q3 + iqr_factor * iqr

        # Pandas comparisons return False for NaN, so NaNs are naturally
        # excluded from both masks below — no need for an explicit dropna
        low_mask = series < lower_bound
        high_mask = series > upper_bound

        outliers: list[Outlier] = []
        for idx, value in series[low_mask].items():
            outliers.append(
                Outlier(row_index=int(idx), value=float(value), side="low")
            )
        for idx, value in series[high_mask].items():
            outliers.append(
                Outlier(row_index=int(idx), value=float(value), side="high")
            )

        columns.append(
            OutlierColumnReport(
                name=str(col_name),
                lower_bound=lower_bound,
                upper_bound=upper_bound,
                outliers=outliers,
                outlier_count=len(outliers),
                outlier_pct=round(100 * len(outliers) / len(non_null), 2),
            )
        )

    return OutlierReport(columns=columns)


def correlation_report(df: pd.DataFrame, min_rows: int = 5) -> CorrelationReport:
    """
    Compute Pearson and Spearman correlations for all pairs of numeric columns.

    Pairs are returned sorted by absolute Pearson correlation descending,
    so the strongest relationships appear first. Pairs involving columns
    with insufficient non-null overlap (fewer than min_rows) are skipped.
    """
    numeric_df = df.select_dtypes(include="number")
    col_names = list(numeric_df.columns)

    pearson_matrix = numeric_df.corr(method="pearson")
    spearman_matrix = numeric_df.corr(method="spearman")

    pairs: list[ColumnCorrelation] = []
    for col_a, col_b in combinations(col_names, 2):
        # Check sufficient overlap (both non-null in same row)
        overlap = numeric_df[[col_a, col_b]].dropna()
        if len(overlap) < min_rows:
            continue

        pearson = float(pearson_matrix.loc[col_a, col_b])
        spearman = float(spearman_matrix.loc[col_a, col_b])

        # Skip if either value is NaN (can happen with zero-variance columns)
        if not (pearson == pearson and spearman == spearman):
            continue

        pairs.append(
            ColumnCorrelation(
                col_a=str(col_a),
                col_b=str(col_b),
                pearson=round(pearson, 4),
                spearman=round(spearman, 4),
                abs_pearson=round(abs(pearson), 4),
            )
        )

    pairs.sort(key=lambda p: p.abs_pearson, reverse=True)
    return CorrelationReport(pairs=pairs)