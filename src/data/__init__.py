"""Data loading and preparation module."""

from .loader import load_data, create_synthetic_data
from .prepare import prepare_for_aggregation

__all__ = ["load_data", "create_synthetic_data", "prepare_for_aggregation"]
