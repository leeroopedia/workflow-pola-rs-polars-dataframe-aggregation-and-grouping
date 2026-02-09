"""Window function implementations using Polars' over() clause.

Window functions compute group-wise values without reducing the number of rows.
Each row gets a value based on its group membership.
"""

import logging

import polars as pl

logger = logging.getLogger(__name__)


def add_rank_within_group(
    df: pl.DataFrame,
    value_column: str,
    partition_by: str | list[str],
    descending: bool = True,
    method: str = "dense",
    alias: str | None = None,
) -> pl.DataFrame:
    """Add a rank column computed within each group.

    Args:
        df: Input DataFrame.
        value_column: Column to rank by.
        partition_by: Column(s) defining the groups.
        descending: If True, highest value gets rank 1.
        method: Ranking method ("dense", "ordinal", "min", "max", "average").
        alias: Output column name. Defaults to "{value_column}_rank".

    Returns:
        DataFrame with an additional rank column.

    Example:
        >>> df = pl.DataFrame({
        ...     "type": ["A", "A", "B", "B"],
        ...     "speed": [10, 20, 15, 25],
        ... })
        >>> add_rank_within_group(df, "speed", "type")
        # Adds "speed_rank" with dense ranking within each type group.
    """
    if alias is None:
        alias = f"{value_column}_rank"

    result = df.with_columns(
        pl.col(value_column)
        .rank(method=method, descending=descending)
        .over(partition_by)
        .alias(alias)
    )
    logger.debug("Added rank column %r partitioned by %s", alias, partition_by)
    return result


def add_cumulative_sum(
    df: pl.DataFrame,
    value_column: str,
    partition_by: str | list[str],
    alias: str | None = None,
) -> pl.DataFrame:
    """Add a cumulative sum column within each group.

    Args:
        df: Input DataFrame.
        value_column: Column to accumulate.
        partition_by: Column(s) defining the groups.
        alias: Output column name. Defaults to "{value_column}_cumsum".

    Returns:
        DataFrame with an additional cumulative sum column.
    """
    if alias is None:
        alias = f"{value_column}_cumsum"

    result = df.with_columns(
        pl.col(value_column).cum_sum().over(partition_by).alias(alias)
    )
    logger.debug("Added cumulative sum column %r partitioned by %s", alias, partition_by)
    return result


def add_group_mean(
    df: pl.DataFrame,
    value_column: str,
    partition_by: str | list[str],
    alias: str | None = None,
) -> pl.DataFrame:
    """Add a column with the group mean broadcast to each row.

    Args:
        df: Input DataFrame.
        value_column: Column to average.
        partition_by: Column(s) defining the groups.
        alias: Output column name. Defaults to "{value_column}_group_mean".

    Returns:
        DataFrame with an additional group mean column.
    """
    if alias is None:
        alias = f"{value_column}_group_mean"

    result = df.with_columns(
        pl.col(value_column).mean().over(partition_by).alias(alias)
    )
    logger.debug("Added group mean column %r partitioned by %s", alias, partition_by)
    return result


def apply_window_functions(
    df: pl.DataFrame,
    value_column: str,
    partition_by: str | list[str],
    operations: list[str] | None = None,
) -> pl.DataFrame:
    """Apply multiple window functions to a DataFrame.

    Args:
        df: Input DataFrame.
        value_column: Column to compute window functions on.
        partition_by: Column(s) defining the groups.
        operations: List of window operations to apply. Supported:
            "rank", "cumulative_sum", "group_mean".
            Defaults to all three.

    Returns:
        DataFrame with additional window function columns.
    """
    if operations is None:
        operations = ["rank", "cumulative_sum", "group_mean"]

    dispatch = {
        "rank": add_rank_within_group,
        "cumulative_sum": add_cumulative_sum,
        "group_mean": add_group_mean,
    }

    for op in operations:
        if op not in dispatch:
            raise ValueError(f"Unknown window operation {op!r}. Choose from: {list(dispatch.keys())}")
        df = dispatch[op](df, value_column, partition_by)
        logger.info("Applied window function: %s", op)

    return df
