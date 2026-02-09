#!/usr/bin/env python3
"""
Run the full DataFrame Aggregation and Grouping pipeline.

Executes all five workflow steps:
  1. Prepare input data
  2. Define grouping keys and aggregate
  3. Build advanced aggregation expressions
  4. Apply window functions
  5. Combine and output results

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --config config/default.yaml
    python scripts/run_pipeline.py --rows 5000 --group-by category region
    python scripts/run_pipeline.py --output-format parquet --output-path output/results
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_data, prepare_for_aggregation
from src.aggregation import group_and_aggregate
from src.windows import apply_window_functions
from src.utils import sort_results, write_output

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_yaml_config(path: str) -> dict:
    """Load a YAML config file if PyYAML is available, otherwise return empty dict."""
    try:
        import yaml

        with open(path) as f:
            return yaml.safe_load(f) or {}
    except ImportError:
        logger.warning("PyYAML not installed; ignoring config file %s", path)
        return {}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--rows", type=int, default=1000,
        help="Number of synthetic rows to generate (default: 1000)",
    )
    parser.add_argument(
        "--group-by", nargs="+", default=["category", "region"],
        help="Columns to group by (default: category region)",
    )
    parser.add_argument(
        "--value-column", type=str, default="amount",
        help="Column to aggregate (default: amount)",
    )
    parser.add_argument(
        "--metrics", nargs="+", default=["sum", "mean", "min", "max", "count"],
        help="Aggregation metrics (default: sum mean min max count)",
    )
    parser.add_argument(
        "--window-partition", type=str, default="category",
        help="Partition column for window functions (default: category)",
    )
    parser.add_argument(
        "--output-format", type=str, default="console",
        choices=["console", "csv", "parquet"],
        help="Output format (default: console)",
    )
    parser.add_argument(
        "--output-path", type=str, default="output/results",
        help="Output file path without extension (default: output/results)",
    )
    parser.add_argument(
        "--sort-by", type=str, default=None,
        help="Column to sort results by",
    )
    args = parser.parse_args()

    # Optionally load YAML config (CLI args take precedence)
    if args.config:
        load_yaml_config(args.config)

    # --- Step 1: Prepare Input Data ---
    logger.info("Step 1: Preparing input data")
    df = load_data(source_type="synthetic", synthetic_rows=args.rows)
    df = prepare_for_aggregation(df)
    logger.info("Input data shape: %s", df.shape)
    print("\n--- Input Data (first 5 rows) ---")
    print(df.head(5))

    # --- Step 2 & 3: Define Grouping Keys and Build Aggregation Expressions ---
    logger.info("Step 2-3: Grouping by %s and aggregating %s", args.group_by, args.value_column)
    agg_result = group_and_aggregate(
        df,
        group_keys=args.group_by,
        value_column=args.value_column,
        metrics=args.metrics,
    )
    print("\n--- Aggregation Results ---")
    print(agg_result)

    # --- Step 4: Apply Window Functions ---
    logger.info("Step 4: Applying window functions partitioned by %s", args.window_partition)
    windowed = apply_window_functions(
        df,
        value_column=args.value_column,
        partition_by=args.window_partition,
        operations=["rank", "cumulative_sum", "group_mean"],
    )
    print("\n--- Window Function Results (first 10 rows) ---")
    print(windowed.head(10))

    # --- Step 5: Combine and Output ---
    logger.info("Step 5: Combining and outputting results")
    sort_col = args.sort_by or f"{args.value_column}_sum"
    if sort_col in agg_result.columns:
        agg_result = sort_results(agg_result, by=sort_col, descending=True)

    print("\n--- Final Sorted Results ---")
    write_output(agg_result, output_format=args.output_format, output_path=args.output_path)

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()
