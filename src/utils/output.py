"""Output utilities for writing results to various formats."""

import logging
from pathlib import Path

import polars as pl

logger = logging.getLogger(__name__)


def write_output(
    df: pl.DataFrame,
    output_format: str = "console",
    output_path: str = "output/results",
) -> None:
    """Write a DataFrame to the specified output format.

    Args:
        df: DataFrame to write.
        output_format: One of "console", "csv", or "parquet".
        output_path: File path (without extension) for csv/parquet output.

    Raises:
        ValueError: If output_format is not recognized.
    """
    if output_format == "console":
        print(df)
        logger.info("Printed DataFrame to console: shape=%s", df.shape)
        return

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if output_format == "csv":
        file_path = path.with_suffix(".csv")
        df.write_csv(file_path)
        logger.info("Wrote CSV to %s", file_path)
    elif output_format == "parquet":
        file_path = path.with_suffix(".parquet")
        df.write_parquet(file_path)
        logger.info("Wrote Parquet to %s", file_path)
    else:
        raise ValueError(f"Unknown output format: {output_format!r}")
