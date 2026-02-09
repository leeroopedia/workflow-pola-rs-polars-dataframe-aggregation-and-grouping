"""Tests for window functions module."""

import polars as pl
import pytest

from src.windows.functions import (
    add_rank_within_group,
    add_cumulative_sum,
    add_group_mean,
    apply_window_functions,
)


@pytest.fixture
def sample_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "category": ["A", "A", "A", "B", "B", "B"],
            "amount": [10.0, 30.0, 20.0, 50.0, 40.0, 60.0],
        }
    )


def test_add_rank_within_group(sample_df: pl.DataFrame) -> None:
    result = add_rank_within_group(sample_df, "amount", "category")
    assert "amount_rank" in result.columns
    assert result.shape[0] == sample_df.shape[0]


def test_add_cumulative_sum(sample_df: pl.DataFrame) -> None:
    result = add_cumulative_sum(sample_df, "amount", "category")
    assert "amount_cumsum" in result.columns
    assert result.shape[0] == sample_df.shape[0]


def test_add_group_mean(sample_df: pl.DataFrame) -> None:
    result = add_group_mean(sample_df, "amount", "category")
    assert "amount_group_mean" in result.columns
    # The group mean for category A should be 20.0
    a_rows = result.filter(pl.col("category") == "A")
    assert a_rows["amount_group_mean"][0] == pytest.approx(20.0)


def test_apply_window_functions(sample_df: pl.DataFrame) -> None:
    result = apply_window_functions(
        sample_df, "amount", "category", ["rank", "group_mean"]
    )
    assert "amount_rank" in result.columns
    assert "amount_group_mean" in result.columns


def test_apply_window_functions_invalid_op(sample_df: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="Unknown window operation"):
        apply_window_functions(sample_df, "amount", "category", ["invalid_op"])
