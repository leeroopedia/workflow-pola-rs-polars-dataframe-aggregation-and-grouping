#!/usr/bin/env python3
"""
Demonstration of Polars window functions using over().

Shows ranking, cumulative operations, and group-broadcast computations.

Usage:
    python scripts/demo_windows.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import polars as pl
from src.data import load_data, prepare_for_aggregation
from src.windows import (
    add_rank_within_group,
    add_cumulative_sum,
    add_group_mean,
)


def main() -> None:
    df = load_data(source_type="synthetic", synthetic_rows=100)
    df = prepare_for_aggregation(df)

    # --- 1. Ranking within groups ---
    print("=" * 60)
    print("1. Rank by amount within each category (dense, descending)")
    print("=" * 60)
    ranked = add_rank_within_group(df, "amount", "category")
    print(
        ranked.select("category", "product", "amount", "amount_rank")
        .sort("category", "amount_rank")
        .head(15)
    )

    # --- 2. Cumulative sum within groups ---
    print("\n" + "=" * 60)
    print("2. Cumulative sum of amount within each category")
    print("=" * 60)
    cumsum = add_cumulative_sum(df, "amount", "category")
    print(
        cumsum.select("category", "amount", "amount_cumsum")
        .head(15)
    )

    # --- 3. Group mean broadcast ---
    print("\n" + "=" * 60)
    print("3. Group mean of amount broadcast to each row")
    print("=" * 60)
    with_mean = add_group_mean(df, "amount", "category")
    result = with_mean.select(
        "category",
        "amount",
        "amount_group_mean",
        (pl.col("amount") - pl.col("amount_group_mean")).alias("diff_from_mean"),
    )
    print(result.head(15))

    # --- 4. Multiple partition keys ---
    print("\n" + "=" * 60)
    print("4. Rank by amount within category + region")
    print("=" * 60)
    multi = add_rank_within_group(df, "amount", ["category", "region"])
    print(
        multi.select("category", "region", "product", "amount", "amount_rank")
        .sort("category", "region", "amount_rank")
        .head(15)
    )

    # --- 5. Advanced: top-N per group using window + filter ---
    print("\n" + "=" * 60)
    print("5. Top 3 items per category by amount")
    print("=" * 60)
    ranked = add_rank_within_group(df, "amount", "category")
    top3 = ranked.filter(pl.col("amount_rank") <= 3)
    print(
        top3.select("category", "product", "amount", "amount_rank")
        .sort("category", "amount_rank")
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
