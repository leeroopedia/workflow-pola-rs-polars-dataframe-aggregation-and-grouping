"""Tests for aggregation module."""

import polars as pl
import pytest

from src.aggregation.groupby import group_and_aggregate
from src.aggregation.expressions import (
    build_basic_agg_exprs,
    build_conditional_agg_expr,
    build_sorted_agg_expr,
)


@pytest.fixture
def sample_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "category": ["A", "A", "B", "B", "A"],
            "region": ["North", "South", "North", "South", "North"],
            "amount": [100.0, 200.0, 300.0, 400.0, 150.0],
            "quantity": [1, 2, 3, 4, 5],
        }
    )


def test_group_and_aggregate_basic(sample_df: pl.DataFrame) -> None:
    result = group_and_aggregate(
        sample_df,
        group_keys=["category"],
        value_column="amount",
        metrics=["sum", "mean"],
        maintain_order=True,
    )
    assert result.shape[0] == 2
    assert "amount_sum" in result.columns
    assert "amount_mean" in result.columns


def test_group_and_aggregate_multi_key(sample_df: pl.DataFrame) -> None:
    result = group_and_aggregate(
        sample_df,
        group_keys=["category", "region"],
        value_column="amount",
        metrics=["sum"],
    )
    assert result.shape[0] <= 4  # At most 4 unique (category, region) pairs


def test_group_and_aggregate_invalid_column(sample_df: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="not found"):
        group_and_aggregate(sample_df, ["nonexistent"], "amount")


def test_build_basic_agg_exprs() -> None:
    exprs = build_basic_agg_exprs("amount", ["sum", "mean", "count"])
    assert len(exprs) == 3


def test_build_basic_agg_exprs_invalid_metric() -> None:
    with pytest.raises(ValueError, match="Unsupported metric"):
        build_basic_agg_exprs("amount", ["invalid_metric"])


def test_build_conditional_agg_expr(sample_df: pl.DataFrame) -> None:
    expr = build_conditional_agg_expr("amount", "region", "North", "sum", "north_total")
    result = sample_df.group_by("category", maintain_order=True).agg(expr)
    assert "north_total" in result.columns


def test_build_sorted_agg_expr(sample_df: pl.DataFrame) -> None:
    expr = build_sorted_agg_expr("region", "amount", descending=True, position="first", alias="top_region")
    result = sample_df.group_by("category", maintain_order=True).agg(expr)
    assert "top_region" in result.columns
