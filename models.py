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