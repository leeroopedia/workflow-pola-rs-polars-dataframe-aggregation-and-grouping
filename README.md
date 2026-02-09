# Polars DataFrame Aggregation and Grouping

> Compute group-by aggregations, window functions, and horizontal fold operations on Polars DataFrames for fast analytical summaries.

## Overview

### What is this?

A ready-to-run workflow that demonstrates how to use [Polars](https://pola.rs/) to group data, compute summary statistics, apply window functions (rankings, running totals), and perform row-wise fold operations. It covers the core analytical building blocks you need when working with tabular data in Polars.

### Why use this?

Polars' expression system is powerful but has a learning curve. This project provides working, well-documented examples of the most common aggregation patterns — from basic `group_by().agg()` to advanced conditional aggregation, `over()` window functions, and `pl.fold` / `pl.sum_horizontal`. Instead of piecing together snippets from docs, you get a structured pipeline with reusable components.

### When to use this?

Use this workflow when you need to:
- Compute summary statistics (sum, mean, min, max) grouped by one or more columns
- Rank items within groups or compute running totals with window functions
- Build conditional aggregations (e.g., sales by region within each category)
- Perform row-wise operations across multiple columns

**Example use cases:**
- Sales analytics: total revenue by product category and region
- Leaderboard ranking: rank users by score within each tier
- Financial reporting: cumulative balances and period-over-period comparisons
- Survey analysis: conditional counts and cross-tabulations

---

## Quick Start

### Prerequisites

- Python 3.10+
- No GPU or special hardware required

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-pola-rs-polars-dataframe-aggregation-and-grouping.git
cd workflow-pola-rs-polars-dataframe-aggregation-and-grouping
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full pipeline with synthetic data
python scripts/run_pipeline.py

# Customize the pipeline
python scripts/run_pipeline.py --rows 5000 --group-by category region --metrics sum mean max

# Output to Parquet
python scripts/run_pipeline.py --output-format parquet --output-path output/results
```

---

## Project Structure

```
workflow-pola-rs-polars-dataframe-aggregation-and-grouping/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Default pipeline configuration
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py             # Data loading (CSV, Parquet, synthetic)
│   │   └── prepare.py            # Type casting and preparation
│   ├── aggregation/
│   │   ├── __init__.py
│   │   ├── groupby.py            # Core group-by logic
│   │   └── expressions.py        # Aggregation expression builders
│   ├── windows/
│   │   ├── __init__.py
│   │   └── functions.py          # Window functions (rank, cumsum, mean)
│   └── utils/
│       ├── __init__.py
│       ├── combine.py            # Fold, horizontal sum, sorting
│       └── output.py             # Write results to console/CSV/Parquet
├── scripts/
│   ├── run_pipeline.py           # Full pipeline entry point
│   ├── demo_aggregations.py      # Aggregation patterns demo
│   ├── demo_windows.py           # Window functions demo
│   └── demo_folds.py             # Fold and horizontal ops demo
├── tests/
│   ├── __init__.py
│   ├── test_aggregation.py
│   ├── test_windows.py
│   └── test_data.py
└── .gitignore
```

**Why this structure?** This is a data processing workflow, so the code is organized by processing responsibility: `data/` handles input, `aggregation/` handles group-by logic, `windows/` handles over() operations, and `utils/` handles output and combination. The `scripts/` directory provides clear entry points for different use cases.

---

## Configuration

### CLI Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--rows` | Number of synthetic data rows | `1000` |
| `--group-by` | Column(s) to group by | `category region` |
| `--value-column` | Column to aggregate | `amount` |
| `--metrics` | Aggregation metrics to compute | `sum mean min max count` |
| `--window-partition` | Partition column for window functions | `category` |
| `--output-format` | Output format: `console`, `csv`, `parquet` | `console` |
| `--output-path` | Output file path (without extension) | `output/results` |
| `--sort-by` | Column to sort final results by | auto |

### YAML Configuration

You can also use `config/default.yaml` for persistent settings:

```bash
python scripts/run_pipeline.py --config config/default.yaml
```

---

## Detailed Usage

### Step-by-Step Guide

The pipeline follows five steps matching the Polars aggregation workflow:

**Step 1 — Prepare Input Data:** Load data from CSV, Parquet, or generate synthetic data. String columns are cast to `Categorical` for faster grouping.

**Step 2 — Define Grouping Keys:** Specify one or more columns to group by. Supports column names and expression-based grouping.

**Step 3 — Build Aggregation Expressions:** Compose metrics like `sum`, `mean`, `min`, `max`, `count`, `median`, `std`, `first`, `last`. Supports conditional and sorted aggregations.

**Step 4 — Apply Window Functions:** Use `over()` to compute per-group values without reducing rows: ranking, cumulative sums, group means.

**Step 5 — Combine and Output:** Sort results, apply horizontal folds, and write to console, CSV, or Parquet.

### Individual Demos

```bash
# Aggregation patterns (group_by, conditional, sorted)
python scripts/demo_aggregations.py

# Window functions (rank, cumsum, group_mean, top-N per group)
python scripts/demo_windows.py

# Horizontal operations (fold, sum_horizontal, concat_str)
python scripts/demo_folds.py
```

### Advanced Options

Use the aggregation expression builders directly in your code:

```python
from src.aggregation.expressions import build_conditional_agg_expr, build_sorted_agg_expr

# Sum of amount where region == "North", per group
expr = build_conditional_agg_expr("amount", "region", "North", "sum", "north_sales")

# Product with highest amount per group
expr = build_sorted_agg_expr("product", "amount", descending=True, position="first")
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses type hints throughout and follows standard Python conventions. Modules have docstrings explaining their purpose, and public functions document their Args, Returns, and Examples.

---

## References

- [Polars Documentation — Aggregation](https://docs.pola.rs/user-guide/expressions/aggregation/)
- [Polars Documentation — Window Functions](https://docs.pola.rs/user-guide/expressions/window/)
- [Polars Documentation — Folds](https://docs.pola.rs/user-guide/expressions/folds/)
- [Polars GitHub Repository](https://github.com/pola-rs/polars)

---

## License

MIT
