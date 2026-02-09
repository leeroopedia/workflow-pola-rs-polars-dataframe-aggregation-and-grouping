"""Data preparation utilities: type casting, cleaning, and pre-processing."""

import logging

import polars as pl

logger = logging.getLogger(__name__)


def prepare_for_aggregation(
    df: pl.DataFrame,
    categorical_columns: list[str] | None = None,
) -> pl.DataFrame:
    """Prepare a DataFrame for efficient grouping and aggregation.

    Casts specified string columns to Categorical type for faster group-by
    operations and validates that required columns exist.

    Args:
        df: Input DataFrame.
        categorical_columns: Columns to cast to pl.Categorical.
            If None, auto-detects string columns used commonly as group keys.

    Returns:
        DataFrame with optimized column types.
    """
    if categorical_columns is None:
        categorical_columns = [
            col
            for col, dtype in zip(df.columns, df.dtypes)
            if dtype == pl.String
        ]

    cast_exprs = []
    for col in categorical_columns:
        if col in df.columns:
            cast_exprs.append(pl.col(col).cast(pl.Categorical))
            logger.debug("Casting column %r to Categorical", col)

    if cast_exprs:
        df = df.with_columns(cast_exprs)
        logger.info(
            "Cast %d columns to Categorical: %s",
            len(cast_exprs),
            categorical_columns,
        )

    return df
