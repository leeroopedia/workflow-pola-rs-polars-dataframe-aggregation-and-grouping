#!/usr/bin/env python3
"""
Interactive demonstration of Polars aggregation patterns.

Shows common aggregation patterns step by step with inline output.

Usage:
    python scripts/demo_aggregations.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import polars as pl
from src.data import load_data, prepare_for_aggregation
from src.aggregation.expressions import (
    build_conditional_agg_expr,
    build_sorted_agg_expr,
)


def main() -> None:
    df = load_data(source_type="synthetic", synthetic_rows=200)
    df = prepare_for_aggregation(df)

    # --- 1. Basic group-by with multiple metrics ---
    print("=" * 60)
    print("1. Basic Group-By: sum and mean by category")
    print("=" * 60)
    result = (
        df.lazy()
        .group_by("category")
        .agg(
            pl.len().alias("row_count"),
            pl.col("amount").sum().alias("total_amount"),
            pl.col("amount").mean().alias("avg_amount"),
            pl.col("quantity").sum().alias("total_quantity"),
        )
        .sort("total_amount", descending=True)
        .collect()
    )
    print(result)

    # --- 2. Multi-key grouping ---
    print("\n" + "=" * 60)
    print("2. Multi-Key Group-By: category + region")
    print("=" * 60)
    result = (
        df.lazy()
        .group_by("category", "region")
        .agg(
            pl.len().alias("count"),
            pl.col("amount").mean().alias("avg_amount"),
        )
        .sort("avg_amount", descending=True)
        .head(10)
        .collect()
    )
    print(result)

    # --- 3. Conditional aggregation ---
    print("\n" + "=" * 60)
    print("3. Conditional Aggregation: sum by region within each category")
    print("=" * 60)
    result = (
        df.lazy()
        .group_by("category")
        .agg(
            build_conditional_agg_expr("amount", "region", "North", "sum", "north_sales"),
            build_conditional_agg_expr("amount", "region", "South", "sum", "south_sales"),
            build_conditional_agg_expr("amount", "region", "East", "sum", "east_sales"),
            build_conditional_agg_expr("amount", "region", "West", "sum", "west_sales"),
        )
        .collect()
    )
    print(result)

    # --- 4. Sorted aggregation ---
    print("\n" + "=" * 60)
    print("4. Sorted Aggregation: top product by amount per category")
    print("=" * 60)
    result = (
        df.lazy()
        .group_by("category")
        .agg(
            build_sorted_agg_expr("product", "amount", descending=True, position="first", alias="top_product"),
            pl.col("amount").max().alias("max_amount"),
            build_sorted_agg_expr("product", "amount", descending=False, position="first", alias="bottom_product"),
            pl.col("amount").min().alias("min_amount"),
        )
        .collect()
    )
    print(result)

    # --- 5. When/Then/Otherwise ---
    print("\n" + "=" * 60)
    print("5. Conditional Columns with when/then/otherwise")
    print("=" * 60)
    result = df.select(
        "category",
        "amount",
        pl.when(pl.col("amount") > 300)
        .then(pl.lit("high"))
        .when(pl.col("amount") > 100)
        .then(pl.lit("medium"))
        .otherwise(pl.lit("low"))
        .alias("amount_tier"),
    ).head(10)
    print(result)

    print("\nDone.")


if __name__ == "__main__":
    main()
