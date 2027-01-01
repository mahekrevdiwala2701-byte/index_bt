"""The results shown by app1.py and app.py. Both pages read this one file, so their numbers are always the same.

All portfolio rules come from the backend (mf_portfolio.py, mf_zone.py, dashboard.py). Change a setting here and
both pages change.
"""
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

import mf_portfolio as mfp
import mf_zone
import tax
from common import CHANNEL_WIDTH, WEEKS_1Y, make_signal
from portfolio import TRI_FILE, WEEKS_PER_YEAR, build_targets, load_tri, metrics, rebalance_bars, tri_curve

# ---------------------------------------------------------------- settings (not shown to the client)

# True  = every decision uses only what was known on that date. Safe to show to a client.
# False = the default settings of the MF Portfolio tab, which also use later data, so results
#         look better than anyone could have got. The page then says so.
ONLY_KNOWN_DATA = False

AMOUNT = 100_000            # ₹ invested on the start date
COST = 0.0                  # share of every rupee bought or sold, e.g. 0.001 = 0.1%
RISK_FREE = 0.06            # used by Sharpe, Sortino and alpha
LAG = 1                     # trade one week after the signal, as in the backend

FUND, INDEX, BENCH = "MF portfolio", "Index only", "Nifty 500 TRI"
# other total return indices on the growth chart and in the table: name -> index in the backend
TRI_LINES = {"Nifty 100 TRI": "Nifty", "Midcap 100 TRI": "Midcap", "Smallcap 100 TRI": "Smallcap"}
# doubling rule, same as the "Nifty TRI Doubling Comparison" sheet
MULTIPLE = 2.0              # 2 = double
MIN_DOUBLED = 0.95          # below this share of start dates doubled, a figure is not final
OURS = "Our portfolio"      # the INDEX line: the indices and gold, held by the signals
DOUBLE_LINES = [OURS, *TRI_LINES, "Gold"]


# ---------------------------------------------------------------- calculation

def signals_known_then(data: dict) -> dict:
    """The backend's signals, but each week's channel is fitted only on the weeks up to it."""
    out = {}
    for title, df in data.items():
        df = df.copy()
        ratio = df["Ratio"].to_numpy(float)
        lower, upper = np.full(len(df), np.nan), np.full(len(df), np.nan)
        for n in range(WEEKS_1Y, len(df) + 1):
            x, y = np.arange(1, n + 1), ratio[:n]
            slope, intercept = np.polyfit(x, y, 1)
            line = intercept + slope * x
            width = CHANNEL_WIDTH * (y - line).std()
            lower[n - 1], upper[n - 1] = line[-1] - width, line[-1] + width
        df["Ratio - Lower channel"], df["Upper channel - Ratio"] = ratio - lower, upper - ratio
        df["Signal"] = make_signal(df, title)
        df["Held"] = df["Signal"].where(df["Signal"] != "avoid").ffill().fillna("none")
        out[title] = df
    return out


@st.cache_data(ttl=3600, show_spinner=False)
def inputs() -> tuple:
    prices, data, _ = mfp.index_inputs()
    return prices, signals_known_then(data) if ONLY_KNOWN_DATA else data


def ratios(curves: dict) -> dict:
    """{line: {measure: value}} from weekly values. Alpha, beta and information ratio are against BENCH."""
    rf = RISK_FREE / WEEKS_PER_YEAR
    b = curves[BENCH].pct_change().dropna()
    out = {}
    for name, eq in curves.items():
        r = eq.pct_change().dropna()
        m = metrics(eq, AMOUNT, RISK_FREE)
        downside = np.sqrt((np.minimum(r - rf, 0) ** 2).mean() * WEEKS_PER_YEAR)
        m["Sortino"] = (r.mean() * WEEKS_PER_YEAR - RISK_FREE) / downside
        m["Beta"] = r.cov(b) / b.var()
        if name != BENCH:
            m["Alpha %"] = ((r.mean() - rf) - m["Beta"] * (b.mean() - rf)) * WEEKS_PER_YEAR * 100
            gap = r - b
            m["Information ratio"] = gap.mean() * WEEKS_PER_YEAR / (gap.std() * np.sqrt(WEEKS_PER_YEAR))
        out[name] = m
    return out


def daily_tri(index: str) -> pd.Series:
    """Every trading day of one TRI file in data/."""
    d = pd.read_csv(TRI_FILE.parent / mfp.INDEX_TRI[index], parse_dates=["Date"]).dropna().sort_values("Date")
    return d.set_index("Date")["TRI"].astype(float)


def weekly_tri(index: str) -> pd.Series:
    """Last value of each week, indexed by week as load_tri() does."""
    d = daily_tri(index)
    return d.groupby(d.index.to_period("W")).last()


def days_to_double(s: pd.Series, taxed: bool) -> pd.Series:
    """For every start date: calendar days until the first later date on which the value after tax is MULTIPLE times
    the start value. NaN = not reached yet. taxed=False: s is a price, so the tax since each start date is taken off
    here. taxed=True: s is already after tax."""
    v, day, long_from = s.to_numpy(float), s.index.to_numpy(), (s.index + tax.YEAR).to_numpy()
    out = np.full(len(v), np.nan)
    for i in range(len(v) - 1):
        g = v[i + 1:] / v[i]
        if not taxed:
            g = g - np.where(day[i + 1:] > long_from[i], tax.LONG_TERM, tax.SHORT_TERM) * np.maximum(g - 1, 0)
        hit = g >= MULTIPLE
        j = hit.argmax()
        if hit[j]:
            out[i] = (day[i + 1 + j] - day[i]) / np.timedelta64(1, "D")
    return pd.Series(out, index=s.index)


def doubling_by_year(lines: dict) -> pd.DataFrame:
    """One row per line and start year: average years to double (only starts that did) and share doubled."""
    rows = []
    for name, s in lines.items():
        days = days_to_double(s, name == OURS)
        g = days.groupby(days.index.year)
        rows.append(pd.DataFrame({"Line": name, "Years": g.mean() / 365, "Share": g.count() / g.size()}))
    return pd.concat(rows).rename_axis("Year").reset_index()


@st.cache_data(show_spinner=False, max_entries=50, ttl=3600)
def calculate(start: date, end: date, rank_w: tuple, stamp: tuple) -> dict:
    prices, data = inputs()
    prices = prices[prices["Date"] <= pd.Timestamp(end)].reset_index(drop=True)
    bars = rebalance_bars(prices["Date"], pd.Timestamp(start), 0)
    targets, _ = build_targets(data, prices, bars, LAG, only_on_change=True, rank_w=rank_w)
    if not targets:
        raise ValueError("no week with all 6 signals")
    basis = mf_zone.KNOWN if ONLY_KNOWN_DATA else mf_zone.WHOLE
    px = mfp.Prices(prices)
    eq, trades, held = mfp.run(px, targets, mfp.zone_picker(basis, (start, end)), COST, AMOUNT)
    index_eq = mfp.run(px, targets, mfp.index_picker, COST, AMOUNT, split=False)[0]
    tri, error = load_tri()
    bench = None if tri is None else tri_curve(prices, tri, min(targets), COST, AMOUNT)
    curves = {FUND: eq, INDEX: index_eq, BENCH: bench}
    # the lines that never sell, before tax: needed to work out the tax for other start dates
    gross = {} if tri is None else {BENCH: tri_curve(prices, tri, min(targets), COST, AMOUNT, taxed=False)}
    for name, index in TRI_LINES.items():               # same money, bought once on the first day and held
        curves[name] = tri_curve(prices, weekly_tri(index), min(targets), COST, AMOUNT)
        gross[name] = tri_curve(prices, weekly_tri(index), min(targets), COST, AMOUNT, taxed=False)
    if any(c is None or c.isna().any() for c in curves.values()):
        raise ValueError(f"missing prices or benchmark ({error})")
    # the TRI files have every trading day; the portfolio and gold have one value a week
    first, last = eq.index[0], eq.index[-1]
    double = {OURS: index_eq, **{n: daily_tri(i).loc[first:last] for n, i in TRI_LINES.items()},
              "Gold": prices.set_index("Date")["Gold"].astype(float).loc[first:last]}
    return {"curves": curves, "gross": gross, "held": held, "trades": trades,
            "ratios": ratios(curves), "doubling": doubling_by_year(double)}