"""Aggregation expression builders.

Provides factory functions for constructing common and advanced
Polars aggregation expressions.
"""

import logging

import polars as pl

logger = logging.getLogger(__name__)

# Mapping from metric name to the Polars Expr method
_METRIC_METHODS: dict[str, str] = {
    "sum": "sum",
    "mean": "mean",
    "min": "min",
    "max": "max",
    "count": "count",
    "median": "median",
    "std": "std",
    "var": "var",
    "first": "first",
    "last": "last",
    "n_unique": "n_unique",
    "len": "len",
}


def build_basic_agg_exprs(
    column: str,
    metrics: list[str],
) -> list[pl.Expr]:
    """Build a list of basic aggregation expressions for a column.

    Args:
        column: Column name to aggregate.
        metrics: Metric names (e.g., "sum", "mean", "max").

    Returns:
        List of Polars Expr objects.

    Raises:
        ValueError: If an unsupported metric name is given.
    """
    exprs = []
    for metric in metrics:
        if metric == "count":
            exprs.append(pl.len().alias(f"{column}_count"))
            continue
        if metric not in _METRIC_METHODS:
            raise ValueError(
                f"Unsupported metric {metric!r}. Choose from: {list(_METRIC_METHODS.keys())}"
            )
        method_name = _METRIC_METHODS[metric]
        expr = getattr(pl.col(column), method_name)().alias(f"{column}_{metric}")
        exprs.append(expr)
    return exprs


def build_conditional_agg_expr(
    column: str,
    condition_column: str,
    condition_value: str,
    metric: str = "sum",
    alias: str | None = None,
) -> pl.Expr:
    """Build a conditional aggregation expression using boolean masking.

    Computes an aggregate where a condition column matches a specific value.

    Args:
        column: Column to aggregate.
        condition_column: Column to filter on.
        condition_value: Value that condition_column must equal.
        metric: Aggregation metric to apply ("sum", "mean", etc.).
        alias: Optional output name. Defaults to "{column}_{metric}_where_{condition_value}".

    Returns:
        A Polars Expr representing the conditional aggregation.

    Example:
        >>> expr = build_conditional_agg_expr("amount", "region", "North", "sum")
        # Equivalent to: (pl.col("amount").filter(pl.col("region") == "North")).sum()
    """
    if alias is None:
        alias = f"{column}_{metric}_where_{condition_value}"

    base = pl.col(column).filter(pl.col(condition_column) == condition_value)
    return getattr(base, metric)().alias(alias)


def build_filtered_agg_expr(
    column: str,
    filter_expr: pl.Expr,
    metric: str = "mean",
    alias: str | None = None,
) -> pl.Expr:
    """Build an aggregation expression with an arbitrary filter.

    Args:
        column: Column to aggregate.
        filter_expr: Boolean expression to filter rows within groups.
        metric: Aggregation metric to apply.
        alias: Output column name.

    Returns:
        A Polars Expr with the filtered aggregation.
    """
    if alias is None:
        alias = f"{column}_{metric}_filtered"

    base = pl.col(column).filter(filter_expr)
    return getattr(base, metric)().alias(alias)


def build_sorted_agg_expr(
    column: str,
    sort_by: str,
    descending: bool = True,
    position: str = "first",
    alias: str | None = None,
) -> pl.Expr:
    """Build an aggregation that picks a value after sorting within groups.

    Args:
        column: Column whose value to extract.
        sort_by: Column to sort by within each group.
        descending: Sort order.
        position: "first" or "last" after sorting.
        alias: Output column name.

    Returns:
        A Polars Expr that sorts within groups and picks first/last.

    Example:
        >>> expr = build_sorted_agg_expr("product", "amount", descending=True, position="first")
        # Gets the product name with the highest amount in each group.
    """
    if alias is None:
        alias = f"{column}_by_{sort_by}_{position}"

    base = pl.col(column).sort_by(sort_by, descending=descending)
    return getattr(base, position)().alias(alias)
