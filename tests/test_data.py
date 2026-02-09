"""Tests for data loading and preparation module."""

import polars as pl

from src.data.loader import create_synthetic_data
from src.data.prepare import prepare_for_aggregation


def test_create_synthetic_data_default() -> None:
    df = create_synthetic_data()
    assert df.shape[0] == 1000
    assert "category" in df.columns
    assert "amount" in df.columns


def test_create_synthetic_data_custom_size() -> None:
    df = create_synthetic_data(n_rows=50)
    assert df.shape[0] == 50


def test_create_synthetic_data_reproducible() -> None:
    df1 = create_synthetic_data(seed=123)
    df2 = create_synthetic_data(seed=123)
    assert df1.equals(df2)


def test_prepare_for_aggregation() -> None:
    df = pl.DataFrame(
        {
            "name": ["Alice", "Bob"],
            "value": [1, 2],
        }
    )
    result = prepare_for_aggregation(df)
    assert result.schema["name"] == pl.Categorical
    assert result.schema["value"] == pl.Int64  # Unchanged
