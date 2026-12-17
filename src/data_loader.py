from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_DATE_CANDIDATES = ("date", "timestamp", "datetime", "time")
_PRICE_CANDIDATES = ("close", "adj close", "adj_close", "price", "value", "nav", "index")


def discover_csv_files(root_dir: Path) -> list[Path]:
    """Return sorted CSV files located in the project root directory."""
    return sorted(p for p in root_dir.glob("*.csv") if p.is_file())


def _asset_label(csv_path: Path) -> str:
    stem = csv_path.stem
    for suffix in ("_historical_data", "_data"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem.replace("_", " ").strip().title()


def _parse_single_csv(csv_path: Path) -> pd.Series:
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"{csv_path.name} is empty.")

    lower_cols = {col.strip().lower(): col for col in df.columns}
    date_col = next((lower_cols[c] for c in _DATE_CANDIDATES if c in lower_cols), df.columns[0])

    price_col = next((lower_cols[c] for c in _PRICE_CANDIDATES if c in lower_cols), None)
    if price_col is None:
        numeric_cols = [c for c in df.select_dtypes(include="number").columns if c != date_col]
        if not numeric_cols:
            raise ValueError(f"No numeric price column found in {csv_path.name}.")
        price_col = numeric_cols[0]

    series_df = pd.DataFrame(
        {
            "date": pd.to_datetime(df[date_col], errors="coerce"),
            "price": pd.to_numeric(df[price_col], errors="coerce"),
        }
    ).dropna()

    series_df = series_df.sort_values("date").drop_duplicates(subset=["date"])
    series_df = series_df.set_index("date")
    series = series_df["price"]
    series.name = _asset_label(csv_path)
    return series


def _generate_sample_prices(periods: int = 756, seed: int = 42) -> pd.DataFrame:
    """Create sample multi-asset daily prices when no CSV files are present."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=periods)
    specs = {
        "Largecap": (0.00045, 0.010, 100.0),
        "Midcap": (0.00055, 0.013, 100.0),
        "Smallcap": (0.00060, 0.016, 100.0),
        "Gold": (0.00032, 0.008, 100.0),
    }

    data: dict[str, np.ndarray] = {}
    for name, (mu, sigma, start) in specs.items():
        returns = rng.normal(loc=mu, scale=sigma, size=periods)
        data[name] = np.round(start * np.cumprod(1.0 + returns), 2)

    return pd.DataFrame(data, index=pd.DatetimeIndex(dates, name="date"))


def load_price_data(root_dir: Path) -> tuple[pd.DataFrame, bool]:
    """Load price data from root CSVs, or fall back to sample series.

    Returns ``(prices_df, from_csv)`` indexed by sorted ``DatetimeIndex``.
    """
    csv_files = discover_csv_files(root_dir)
    if not csv_files:
        return _generate_sample_prices(), False

    series_list = [_parse_single_csv(path) for path in csv_files]
    prices = pd.concat(series_list, axis=1).sort_index().ffill().dropna()
    prices.index.name = "date"
    return prices, True
