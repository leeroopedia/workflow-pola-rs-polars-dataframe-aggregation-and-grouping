"""Core group-by aggregation logic."""

import logging

import polars as pl

from .expressions import build_basic_agg_exprs

logger = logging.getLogger(__name__)


def group_and_aggregate(
    df: pl.DataFrame,
    group_keys: list[str],
    value_column: str,
    metrics: list[str] | None = None,
    maintain_order: bool = False,
) -> pl.DataFrame:
    """Group a DataFrame by specified keys and compute aggregation metrics.

    Args:
        df: Input DataFrame.
        group_keys: Column names to group by.
        value_column: Column to aggregate.
        metrics: List of aggregation metric names. Supported:
            "sum", "mean", "min", "max", "count", "median", "std", "first", "last".
            Defaults to ["sum", "mean", "min", "max", "count"].
        maintain_order: If True, preserve input row order in groups.

    Returns:
        DataFrame with one row per group and the requested aggregation columns.

    Example:
        >>> import polars as pl
        >>> df = pl.DataFrame({
        ...     "category": ["A", "A", "B", "B"],
        ...     "amount": [10, 20, 30, 40],
        ... })
        >>> group_and_aggregate(df, ["category"], "amount", ["sum", "mean"])
        shape: (2, 3)
        ┌──────────┬────────────┬─────────────┐
        │ category ┆ amount_sum ┆ amount_mean │
        │ ---      ┆ ---        ┆ ---         │
        │ str      ┆ i64        ┆ f64         │
        ╞══════════╪════════════╪═════════════╡
        │ A        ┆ 30         ┆ 15.0        │
        │ B        ┆ 70         ┆ 35.0        │
        └──────────┴────────────┴─────────────┘
    """
    if metrics is None:
        metrics = ["sum", "mean", "min", "max", "count"]

    for key in group_keys:
        if key not in df.columns:
            raise ValueError(f"Group key {key!r} not found in DataFrame columns: {df.columns}")
    if value_column not in df.columns:
        raise ValueError(f"Value column {value_column!r} not found in DataFrame columns: {df.columns}")

    agg_exprs = build_basic_agg_exprs(value_column, metrics)

    logger.info(
        "Grouping by %s with %d aggregation metrics on %r",
        group_keys,
        len(agg_exprs),
        value_column,
    )

    result = (
        df.lazy()
        .group_by(group_keys, maintain_order=maintain_order)
        .agg(agg_exprs)
        .collect()
    )

    logger.info("Aggregation result: shape=%s", result.shape)
    return result
