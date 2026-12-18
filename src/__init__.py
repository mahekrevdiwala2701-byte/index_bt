"""Core data loading and portfolio backtesting utilities."""
"""src package."""

from src.backtester import BacktestResult, run_backtest
from src.data_loader import discover_csv_files, load_price_data

__all__ = [
    "BacktestResult",
    "discover_csv_files",
    "load_price_data",
    "run_backtest",
]

