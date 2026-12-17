from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

_TRADING_DAYS_PER_YEAR = 252

_REBALANCE_FREQS = {
    "None": None,
    "Monthly": "ME",
    "Quarterly": "QE",
    "Yearly": "YE",
}


@dataclass(frozen=True)
class BacktestResult:
    """Container for portfolio equity curve, drawdowns, and summary metrics."""

    equity_curve: pd.DataFrame
    drawdown_curve: pd.DataFrame
    metrics: dict[str, float]


def _rebalance_dates(index: pd.DatetimeIndex, freq_code: str | None) -> set[pd.Timestamp]:
    if freq_code is None or index.empty:
        return set()
    grouped = pd.Series(index, index=index).resample(freq_code).last().dropna()
    return set(grouped.tolist())


def run_backtest(
    prices: pd.DataFrame,
    weights: dict[str, float],
    rebalance: str = "Monthly",
    initial_capital: float = 100_000.0,
) -> BacktestResult:
    """Run a multi-asset portfolio backtest on aligned daily prices."""
    if prices.empty:
        raise ValueError("Price dataset is empty.")

    assets = [col for col in prices.columns if weights.get(col, 0.0) > 0.0]
    if not assets:
        raise ValueError("At least one asset must have a positive allocation weight.")

    raw_weights = np.array([weights[a] for a in assets], dtype=float)
    target_weights = raw_weights / raw_weights.sum()

    asset_prices = prices[assets].astype(float)
    returns = asset_prices.pct_change().fillna(0.0)

    freq_code = _REBALANCE_FREQS.get(rebalance)
    rebal_dates = _rebalance_dates(asset_prices.index, freq_code)

    holdings = initial_capital * target_weights
    portfolio_values = np.empty(len(asset_prices), dtype=float)

    for i, (dt, row_ret) in enumerate(returns.iterrows()):
        if i > 0:
            holdings = holdings * (1.0 + row_ret.to_numpy(dtype=float))
        total_value = float(holdings.sum())
        portfolio_values[i] = total_value
        if dt in rebal_dates:
            holdings = total_value * target_weights

    portfolio_series = pd.Series(portfolio_values, index=asset_prices.index, name="Portfolio")
    normalized_assets = asset_prices.div(asset_prices.iloc[0]).mul(initial_capital)

    equity_df = pd.concat([portfolio_series, normalized_assets], axis=1)
    equity_df = equity_df.round(2).reset_index()
    equity_df["date"] = pd.to_datetime(equity_df["date"]).dt.strftime("%Y-%m-%d")

    running_peak = portfolio_series.cummax()
    drawdown_pct = ((portfolio_series / running_peak) - 1.0) * 100.0
    drawdown_df = pd.DataFrame(
        {
            "date": pd.to_datetime(asset_prices.index).strftime("%Y-%m-%d"),
            "Drawdown (%)": np.round(drawdown_pct.to_numpy(), 2),
        }
    )

    daily_ret = portfolio_series.pct_change().dropna()
    n_days = max(len(portfolio_series) - 1, 1)
    years = n_days / _TRADING_DAYS_PER_YEAR

    total_return_pct = ((portfolio_values[-1] / initial_capital) - 1.0) * 100.0
    cagr_pct = (((portfolio_values[-1] / initial_capital) ** (1.0 / years)) - 1.0) * 100.0 if years > 0 else 0.0
    ann_vol_pct = float(daily_ret.std(ddof=1) * np.sqrt(_TRADING_DAYS_PER_YEAR) * 100.0) if len(daily_ret) > 1 else 0.0
    sharpe = (
        float((daily_ret.mean() / daily_ret.std(ddof=1)) * np.sqrt(_TRADING_DAYS_PER_YEAR))
        if len(daily_ret) > 1 and daily_ret.std(ddof=1) > 0
        else 0.0
    )
    max_drawdown_pct = float(drawdown_pct.min())

    metrics = {
        "final_value": float(portfolio_values[-1]),
        "total_return_pct": float(total_return_pct),
        "cagr_pct": float(cagr_pct),
        "ann_vol_pct": float(ann_vol_pct),
        "sharpe": float(sharpe),
        "max_drawdown_pct": float(max_drawdown_pct),
    }

    return BacktestResult(
        equity_curve=equity_df,
        drawdown_curve=drawdown_df,
        metrics=metrics,
    )
