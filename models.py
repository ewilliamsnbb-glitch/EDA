from pydantic import BaseModel


class ColumnProfile(BaseModel):
    """Structured metadata about one column of a DataFrame."""

    name: str
    dtype: str
    non_null_count: int
    null_count: int
    null_pct: float
    n_unique: int


class SchemaProfile(BaseModel):
    """Structured metadata about a whole DataFrame's schema."""

    n_rows: int
    n_columns: int
    columns: list[ColumnProfile]


class NumericColumnSummary(BaseModel):
    """Summary statistics for a single numeric column."""

    name: str
    count: int
    mean: float
    median: float
    std: float
    min: float
    q1: float
    q3: float
    max: float
    skew: float


class NumericSummary(BaseModel):
    """Summary statistics for all numeric columns of a DataFrame."""

    columns: list[NumericColumnSummary]    