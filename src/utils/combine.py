"""Result combination utilities: sorting, folding, and horizontal operations."""

import logging
import operator
from typing import Callable

import polars as pl

logger = logging.getLogger(__name__)


def sort_results(
    df: pl.DataFrame,
    by: str | list[str],
    descending: bool = True,
) -> pl.DataFrame:
    """Sort a DataFrame by one or more columns.

    Args:
        df: Input DataFrame.
        by: Column(s) to sort by.
        descending: Sort in descending order.

    Returns:
        Sorted DataFrame.
    """
    result = df.sort(by, descending=descending)
    logger.debug("Sorted by %s (descending=%s)", by, descending)
    return result


def horizontal_sum(
    df: pl.DataFrame,
    columns: list[str],
    alias: str = "row_sum",
) -> pl.DataFrame:
    """Compute the row-wise sum across specified columns.

    Uses pl.sum_horizontal for efficient row-wise summation.

    Args:
        df: Input DataFrame.
        columns: Columns to sum across.
        alias: Name for the result column.

    Returns:
        DataFrame with an additional row-sum column.

    Example:
        >>> df = pl.DataFrame({"a": [1, 2], "b": [10, 20]})
        >>> horizontal_sum(df, ["a", "b"])
        # Adds "row_sum" column with values [11, 22].
    """
    result = df.with_columns(
        pl.sum_horizontal([pl.col(c) for c in columns]).alias(alias)
    )
    logger.debug("Computed horizontal sum across %s as %r", columns, alias)
    return result


def horizontal_fold(
    df: pl.DataFrame,
    columns: list[str],
    function: Callable = operator.add,
    acc_value: int | float = 0,
    alias: str = "fold_result",
) -> pl.DataFrame:
    """Apply a fold (reduce) operation across columns for each row.

    Args:
        df: Input DataFrame.
        columns: Columns to fold across.
        function: Binary function to apply (e.g., operator.add, operator.mul).
        acc_value: Initial accumulator value.
        alias: Name for the result column.

    Returns:
        DataFrame with an additional fold result column.

    Example:
        >>> df = pl.DataFrame({"a": [1, 2], "b": [10, 20]})
        >>> horizontal_fold(df, ["a", "b"], operator.mul, acc_value=1, alias="product")
        # Adds "product" column with values [10, 40].
    """
    result = df.with_columns(
        pl.fold(
            acc=pl.lit(acc_value),
            function=function,
            exprs=[pl.col(c) for c in columns],
        ).alias(alias)
    )
    logger.debug("Computed horizontal fold across %s as %r", columns, alias)
    return result


def concat_string_columns(
    df: pl.DataFrame,
    columns: list[str],
    separator: str = " ",
    alias: str = "concatenated",
) -> pl.DataFrame:
    """Concatenate string representations of columns row-wise.

    Args:
        df: Input DataFrame.
        columns: Columns to concatenate.
        separator: Separator between column values.
        alias: Name for the result column.

    Returns:
        DataFrame with an additional concatenated string column.
    """
    result = df.with_columns(
        pl.concat_str([pl.col(c) for c in columns], separator=separator).alias(alias)
    )
    logger.debug("Concatenated columns %s as %r", columns, alias)
    return result
