"""Data loading utilities for CSV, Parquet, and synthetic data generation."""

import logging
from typing import Optional

import numpy as np
import polars as pl

logger = logging.getLogger(__name__)


def load_data(
    source_type: str = "synthetic",
    source_path: str = "",
    synthetic_rows: int = 1000,
    schema_overrides: Optional[dict[str, pl.DataType]] = None,
) -> pl.DataFrame:
    """Load a DataFrame from the specified source.

    Args:
        source_type: One of "csv_url", "csv_file", "parquet", or "synthetic".
        source_path: File path or URL for csv/parquet sources.
        synthetic_rows: Number of rows when using synthetic data.
        schema_overrides: Optional column type overrides for CSV loading.

    Returns:
        A Polars DataFrame ready for aggregation.

    Raises:
        ValueError: If source_type is unrecognized or source_path is missing.
    """
    if source_type == "synthetic":
        logger.info("Generating synthetic dataset with %d rows", synthetic_rows)
        return create_synthetic_data(synthetic_rows)

    if not source_path:
        raise ValueError(f"source_path is required for source_type={source_type!r}")

    if source_type in ("csv_url", "csv_file"):
        logger.info("Reading CSV from %s", source_path)
        return pl.read_csv(source_path, schema_overrides=schema_overrides)

    if source_type == "parquet":
        logger.info("Reading Parquet from %s", source_path)
        return pl.read_parquet(source_path)

    raise ValueError(f"Unknown source_type: {source_type!r}")


def create_synthetic_data(n_rows: int = 1000, seed: int = 42) -> pl.DataFrame:
    """Generate a synthetic sales-like DataFrame for demonstration.

    Args:
        n_rows: Number of rows to generate.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with columns: id, category, region, product, amount, quantity, date.
    """
    rng = np.random.default_rng(seed)

    categories = ["Electronics", "Clothing", "Food", "Books", "Home"]
    regions = ["North", "South", "East", "West"]
    products = [
        "Widget", "Gadget", "Gizmo", "Doohickey", "Thingamajig",
        "Sprocket", "Cog", "Gear", "Bolt", "Nut",
    ]

    df = pl.DataFrame(
        {
            "id": list(range(1, n_rows + 1)),
            "category": rng.choice(categories, n_rows).tolist(),
            "region": rng.choice(regions, n_rows).tolist(),
            "product": rng.choice(products, n_rows).tolist(),
            "amount": (rng.uniform(5.0, 500.0, n_rows)).round(2).tolist(),
            "quantity": rng.integers(1, 50, n_rows).tolist(),
            "date": pl.date_range(
                pl.date(2024, 1, 1),
                pl.date(2024, 12, 31),
                eager=True,
            )
            .sample(n_rows, with_replacement=True, seed=seed)
            .sort()
            .to_list(),
        }
    )

    logger.info("Created synthetic DataFrame: shape=%s", df.shape)
    return df
