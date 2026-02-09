#!/usr/bin/env python3
"""
Demonstration of Polars horizontal fold and sum operations.

Shows row-wise computations across multiple columns using
pl.fold, pl.sum_horizontal, and pl.concat_str.

Usage:
    python scripts/demo_folds.py
"""

import operator
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import polars as pl


def main() -> None:
    # --- 1. Horizontal sum with pl.sum_horizontal ---
    print("=" * 60)
    print("1. Horizontal sum using pl.sum_horizontal")
    print("=" * 60)
    df = pl.DataFrame(
        {
            "label": ["foo", "bar", "spam"],
            "a": [1, 2, 3],
            "b": [10, 20, 30],
            "c": [100, 200, 300],
        }
    )
    result = df.select(
        "label",
        "a",
        "b",
        "c",
        pl.sum_horizontal("a", "b", "c").alias("row_sum"),
    )
    print(result)

    # --- 2. Fold with addition ---
    print("\n" + "=" * 60)
    print("2. Fold with operator.add (equivalent to sum_horizontal)")
    print("=" * 60)
    result = df.select(
        "label",
        pl.fold(
            acc=pl.lit(0),
            function=operator.add,
            exprs=pl.col("a", "b", "c"),
        ).alias("fold_sum"),
        pl.sum_horizontal("a", "b", "c").alias("horz_sum"),
    )
    print(result)

    # --- 3. Fold with multiplication ---
    print("\n" + "=" * 60)
    print("3. Fold with operator.mul (row-wise product)")
    print("=" * 60)
    result = df.select(
        "label",
        pl.fold(
            acc=pl.lit(1),
            function=operator.mul,
            exprs=pl.col("a", "b", "c"),
        ).alias("row_product"),
    )
    print(result)

    # --- 4. Conditional fold (all columns > threshold) ---
    print("\n" + "=" * 60)
    print("4. Conditional fold: filter rows where all numeric cols > 1")
    print("=" * 60)
    numeric_df = pl.DataFrame(
        {
            "a": [1, 2, 3],
            "b": [0, 1, 2],
            "c": [5, 5, 5],
        }
    )
    print("Input:")
    print(numeric_df)
    filtered = numeric_df.filter(
        pl.fold(
            acc=pl.lit(True),
            function=lambda acc, x: acc & x,
            exprs=pl.all() > 1,
        )
    )
    print("\nRows where all columns > 1:")
    print(filtered)

    # --- 5. String concatenation ---
    print("\n" + "=" * 60)
    print("5. Concatenate columns with pl.concat_str")
    print("=" * 60)
    str_df = pl.DataFrame(
        {
            "first": ["Alice", "Bob", "Carol"],
            "middle": ["M.", "J.", "K."],
            "last": ["Smith", "Jones", "Brown"],
        }
    )
    result = str_df.select(
        pl.concat_str(["first", "middle", "last"], separator=" ").alias("full_name"),
    )
    print(result)

    print("\nDone.")


if __name__ == "__main__":
    main()
