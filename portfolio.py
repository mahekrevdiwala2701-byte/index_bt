"""Portfolio tab: what if you had invested using the Signal Dashboard weights (default 50/30/20, lowest asset left out)?

The portfolio is long-only and always fully invested. By default the 6 ratio signals are
checked every week and the portfolio is rebalanced only in a week where at least one signal
changed (a fixed calendar schedule can be picked instead). On every rebalance it reads the
6 ratio signals, ranks Nifty / Midcap / Smallcap / Gold by votes, and buys the rank weights
from dashboard.py (WEIGHT_SCHEMES; default 50/30/20 with the lowest asset left out). Weekly closes are used, so everything happens on weekly bars.

Nifty TRI (total return index, dividends reinvested) is added as a benchmark only. It is not
one of the 4 assets the portfolio can hold.
"""

from datetime import date
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import tax
from common import GOLD_GID, LARGECAP_GID, MIDCAP_GID, SMALLCAP_GID, load_index
from dashboard import (INDICES, RANK_WEIGHTS, WEIGHT_SCHEMES, scheme_text, RATIOS, SIGNAL_COLS, build_signal_data,
                       changed_signals, colour, label, rank_weights, scores, signal_colour,
                       signals_for, weights)

ASSET_GIDS = {"Nifty": LARGECAP_GID, "Midcap": MIDCAP_GID,
              "Smallcap": SMALLCAP_GID, "Gold": GOLD_GID}

# Nifty 500 TRI, saved by download_tri.py (columns Date, TRI)
TRI_FILE = Path(__file__).resolve().parent / "data" / "nifty500_tri.csv"
TRI_NAME = "Nifty 500 TRI buy & hold"

# rebalance every N months (0 = every week).
# ON_CHANGE = check the 6 signals every week and rebalance only in a week where at least one
# of them changed (the first purchase is always made).
ON_CHANGE = "change"
FREQ = {"Weekly check: rebalance when any signal changes": ON_CHANGE,
        "Yearly": 12, "Half-yearly": 6, "Quarterly": 3, "Monthly": 1,
        "Every week (always)": 0}

WEEKS_PER_YEAR = 52
EQUAL = {name: 1 / len(INDICES) for name in INDICES}

COLOURS = {"Portfolio": "#f43f5e", "Equal weight": "#94a3b8",
           "Nifty": "#3b82f6", "Midcap": "#f59e0b", "Smallcap": "#10b981", "Gold": "#8b5cf6",
           "Nifty 500 TRI": "#06b6d4"}
BENCHMARKS = ["Equal weight", TRI_NAME] + [f"{n} buy & hold" for n in INDICES]


def strategy_colour(label: str) -> str:
    return COLOURS.get(label, COLOURS.get(label.replace(" buy & hold", ""), "#64748b"))


def inr(x: float) -> str:
    """Rupees with Indian digit grouping: 1234567 -> ₹12,34,567."""
    digits = f"{abs(round(x)):d}"
    if len(digits) > 3:
        head, tail = digits[:-3], digits[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        digits = ",".join(parts + [tail])
    return ("-" if x < 0 else "") + "₹" + digits


# ---------------------------------------------------------------- data

@st.cache_data(ttl=300)
def load_prices() -> pd.DataFrame:
    """Weekly closes of the 4 assets on the weeks where all 4 have a price."""
    frames = []
    for name, gid in ASSET_GIDS.items():
        d = load_index(gid)[["Date", "Close"]]
        d = d.assign(Week=d["Date"].dt.to_period("W")).drop_duplicates("Week", keep="last")
        frames.append(d.set_index("Week").rename(columns={"Date": f"{name} date", "Close": name}))
    both = pd.concat(frames, axis=1, join="inner").sort_index()
    if len(both) < 2:
        raise ValueError("Nifty, Midcap, Smallcap and Gold have no weeks in common")
    both["Date"] = both[[f"{n} date" for n in ASSET_GIDS]].max(axis=1)
    return both[["Date", *ASSET_GIDS]].reset_index(drop=True)


@st.cache_data(ttl=300)
def load_tri():
    """Weekly closes of Nifty 500 TRI, indexed by week period. Returns (series, error)."""
    try:
        d = pd.read_csv(TRI_FILE).rename(columns={"TRI": "Close"})
        d["Date"] = pd.to_datetime(d["Date"], format="%Y-%m-%d", errors="coerce")
        d["Close"] = pd.to_numeric(d["Close"], errors="coerce")
        d = d.dropna().sort_values("Date")
        if d.empty:
            raise ValueError("no valid date / value rows found")
        d = d.assign(Week=d["Date"].dt.to_period("W")).drop_duplicates("Week", keep="last")
        return d.set_index("Week")["Close"].astype(float).sort_index(), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


@st.cache_data(ttl=300)
def signal_data() -> dict:
    return build_signal_data()


# ---------------------------------------------------------------- backtest

def rebalance_bars(dates: pd.Series, start: pd.Timestamp, months: int) -> list:
    """Row numbers (in the weekly price table) where the portfolio is rebalanced.
    A date inside a week uses that week's last trading day."""
    d = dates.to_numpy()
    first = int(np.searchsorted(d, start.to_datetime64(), side="left"))
    if first >= len(d):
        return []
    if months == 0 or months == ON_CHANGE:          # every weekly bar is checked
        return list(range(first, len(d)))
    bars, k = [first], 1
    while True:
        t = start + pd.DateOffset(months=months * k)
        if t > dates.iloc[-1]:
            break
        i = int(np.searchsorted(d, t.to_datetime64(), side="left"))
        if i > bars[-1]:
            bars.append(i)
        k += 1
    return bars


def build_targets(data: dict, prices: pd.DataFrame, bars: list, lag: int,
                  only_on_change: bool = False, rank_w=RANK_WEIGHTS):
    """Target weights (0 to 1) for each rebalance bar, plus a table of the signals behind them.
    A bar is skipped while any of the 6 signals is missing (e.g. before Gold data starts).
    only_on_change=True: bars are checked every week, but a bar becomes a rebalance only if
    at least one of the 6 signals is different from the previous week's (first bar always buys)."""
    targets, rows = {}, []
    prev = None
    for i in bars:
        j = i - lag                      # the bar whose signals we read
        if j < 0:
            continue
        signals, used = signals_for(data, prices["Date"].iloc[j])
        if not all(signals.values()):
            continue
        changes = changed_signals(prev, signals)
        if only_on_change and prev is not None and not changes:
            continue                     # nothing changed this week: hold, no trade
        prev = signals
        pct = rank_weights(scores(signals), rank_w)
        targets[i] = {n: pct[n] / 100 for n in INDICES}
        row = {"Trade date": prices["Date"].iloc[i],
               "Signal week": used - pd.Timedelta(days=used.weekday())}
        row.update({RATIOS[t][0]: label(s) for t, s in signals.items()})
        row["Changed"] = ", ".join(changes) if changes else "START"
        row.update({f"{n} %": pct[n] for n in INDICES})
        row["_bar"] = i
        rows.append(row)
    return targets, pd.DataFrame(rows)


def backtest(prices: pd.DataFrame, targets: dict, cost: float, initial: float):
    """Buy the target weights on each rebalance bar, hold in between.
    cost = fraction of every rupee bought or sold. Tax (tax.py) is paid on every sale.
    Returns (value after tax if all is sold on that day, trade log)."""
    px = prices[INDICES].to_numpy(dtype=float)
    days = pd.DatetimeIndex(prices["Date"])
    first = min(targets)
    units = np.zeros(len(INDICES))
    lots = [tax.Lots() for _ in INDICES]
    cash = float(initial)                            # only before the first purchase
    equity, log = [], {}
    for i in range(first, len(prices)):
        if i in targets:
            w = np.array([targets[i][n] for n in INDICES], dtype=float)
            current = units * px[i]
            before = after = float(current.sum()) + cash
            for _ in range(100):                     # cost and tax depend on the trades, and the trades on them
                change = after * w - current
                sold = np.minimum(np.maximum(-change, 0) / px[i], units)
                fee = float(np.abs(change).sum()) * cost
                due = sum(x.tax(days[i], n, p * (1 - cost))[1] for x, n, p in zip(lots, sold, px[i]))
                last, after = after, before - fee - due
                if abs(after - last) < 1e-9 * before:
                    break
            for k, x in enumerate(lots):
                if sold[k] > 0:
                    x.sell(days[i], sold[k], px[i][k] * (1 - cost))
                elif change[k] > 0:
                    x.buy(days[i], change[k] / px[i][k], change[k] * (1 + cost))
            units, cash = after * w / px[i], 0.0
            log[i] = {"Traded % of portfolio": float(np.abs(change).sum()) / before * 100,
                      "Cost": fee, "Tax": due, "Value after": after}
        equity.append(float((units * px[i]).sum()) - sum(x.due(days[i], p) for x, p in zip(lots, px[i])))
    return pd.Series(equity, index=days[first:]), pd.DataFrame.from_dict(log, orient="index")


def tri_curve(prices: pd.DataFrame, tri: pd.Series, first: int, cost: float, initial: float, taxed: bool = True):
    """Buy Nifty TRI on bar `first` (same day as the portfolio's first purchase) and hold.
    TRI weeks are matched to the portfolio's weekly bars; a missing TRI week uses the last
    known value. Same entry cost as the other buy & hold curves. None if TRI has no data.
    taxed: the value left after tax if it is sold on that day."""
    weeks = prices["Date"].dt.to_period("W")
    px = tri.reindex(weeks).ffill().to_numpy(dtype=float)[first:]
    if len(px) == 0 or np.isnan(px[0]):
        return None
    px = pd.Series(px).ffill().to_numpy()
    value0 = initial * (1 - cost)
    equity = value0 * px / px[0]
    out = pd.Series(equity, index=pd.DatetimeIndex(prices["Date"].iloc[first:]))
    return tax.after_tax(out, initial) if taxed else out


# ---------------------------------------------------------------- numbers

def metrics(eq: pd.Series, initial: float, rf: float) -> dict:
    ret = eq.pct_change().dropna()
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    final = float(eq.iloc[-1])
    cagr = (final / initial) ** (1 / years) - 1 if years > 0 else np.nan
    vol = float(ret.std(ddof=1) * np.sqrt(WEEKS_PER_YEAR)) if len(ret) > 1 else np.nan
    peak = np.maximum(eq.cummax(), initial)
    mdd = float((eq / peak - 1).min())
    sharpe = (ret.mean() * WEEKS_PER_YEAR - rf) / vol if vol and vol > 0 else np.nan
    return {"Final value": final, "Total return %": (final / initial - 1) * 100,
            "CAGR %": cagr * 100, "Volatility %": vol * 100, "Max drawdown %": mdd * 100,
            "Sharpe": sharpe, "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
            "Years": years}


def drawdown(eq: pd.Series, initial: float) -> pd.Series:
    return (eq / np.maximum(eq.cummax(), initial) - 1) * 100


def yearly_returns(curves: dict, initial: float) -> pd.DataFrame:
    """Calendar-year return in %. The first and last years are part years."""
    out = {}
    for name, eq in curves.items():
        ends = eq.groupby(eq.index.year).last()
        prev = ends.shift(1)
        prev.iloc[0] = initial
        out[name] = (ends / prev - 1) * 100
    df = pd.DataFrame(out)
    df.index.name = "Year"
    return df


# ---------------------------------------------------------------- charts

def curve_chart(curves: dict, names: list, title: str, log: bool = False, money: bool = True):
    long = pd.concat([curves[n].rename("Value").rename_axis("Date").reset_index().assign(Strategy=n)
                      for n in names])
    colour_scale = alt.Scale(domain=names, range=[strategy_colour(n) for n in names])
    fmt = ",.0f" if money else ".1f"
    chart = alt.Chart(long).mark_line().encode(
        x=alt.X("Date:T", title=None),
        y=alt.Y("Value:Q", title=title,
                scale=alt.Scale(type="log" if log else "linear", zero=False)),
        color=alt.Color("Strategy:N", title=None, scale=colour_scale,
                        legend=alt.Legend(orient="top")),
        strokeWidth=alt.condition(alt.datum.Strategy == "Portfolio", alt.value(3), alt.value(1.5)),
        tooltip=[alt.Tooltip("Date:T", format="%d/%m/%Y"), "Strategy:N",
                 alt.Tooltip("Value:Q", title=title, format=fmt)],
    )
    st.altair_chart(chart.properties(height=380).interactive(), use_container_width=True)


def allocation_chart(table: pd.DataFrame, last_date: pd.Timestamp):
    wide = table[["Trade date", *[f"{n} %" for n in INDICES]]].copy()
    wide.columns = ["Date", *INDICES]
    end = wide.iloc[[-1]].copy()
    end["Date"] = last_date                      # carry the last weights to the end
    long = pd.concat([wide, end]).melt("Date", var_name="Asset", value_name="Weight")
    chart = alt.Chart(long).mark_area(interpolate="step-after").encode(
        x=alt.X("Date:T", title=None),
        y=alt.Y("Weight:Q", title="Weight %", stack="zero", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Asset:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=INDICES, range=[COLOURS[n] for n in INDICES])),
        order=alt.Order("Asset:N"),
        tooltip=[alt.Tooltip("Date:T", format="%d/%m/%Y"), "Asset:N",
                 alt.Tooltip("Weight:Q", format=".1f")],
    )
    st.altair_chart(chart.properties(height=300), use_container_width=True)


def weight_stints(table: pd.DataFrame, prices: pd.DataFrame, end_bar: int) -> pd.DataFrame:
    """One row per stint: a run of rebalances where an index kept the same weight.
    The stint lasts from the trade where it got that weight until the trade where its weight
    changed (or the end date). Return = the index's own price change over the stint.
    Avg of 4 = average return of the 4 indices over the same weeks, so
    Excess = how much better (or worse) this index did than the average.
    The signal 'worked' if a bigger-than-equal weight beat the average, or a smaller one
    lagged it."""
    bars = table["_bar"].tolist()
    equal = 100 / len(INDICES)
    rows = []
    for n in INDICES:
        w = table[f"{n} %"].tolist()
        k = 0
        while k < len(bars):
            m = k
            while m + 1 < len(bars) and w[m + 1] == w[k]:
                m += 1
            a = bars[k]
            b = bars[m + 1] if m + 1 < len(bars) else end_bar
            k = m + 1
            if b <= a:
                continue
            rets = {x: (prices[x].iloc[b] / prices[x].iloc[a] - 1) * 100 for x in INDICES}
            avg = sum(rets.values()) / len(rets)
            excess = rets[n] - avg
            if w[m] > equal:
                worked = excess > 0
            elif w[m] < equal:
                worked = excess < 0
            else:
                worked = None
            rows.append({"Index": n, "Weight %": w[m],
                         "From": prices["Date"].iloc[a], "To": prices["Date"].iloc[b],
                         "Weeks": b - a, "Index return %": rets[n], "Avg of 4 %": avg,
                         "Excess %": excess, "Worked": worked,
                         "Still held": b == end_bar and m == len(bars) - 1})
    return pd.DataFrame(rows)


def worm_chart(table: pd.DataFrame, last_date: pd.Timestamp, rank_w):
    """One line per index: its weight over time (stepped). Where a line sits shows its rank."""
    wide = table[["Trade date", *[f"{n} %" for n in INDICES]]].copy()
    wide.columns = ["Date", *INDICES]
    end = wide.iloc[[-1]].copy()
    end["Date"] = last_date
    long = pd.concat([wide, end]).melt("Date", var_name="Index", value_name="Weight")
    levels = sorted(set(rank_w))
    chart = alt.Chart(long).mark_line(interpolate="step-after", strokeWidth=3).encode(
        x=alt.X("Date:T", title=None),
        y=alt.Y("Weight:Q", title="Weight %",
                scale=alt.Scale(domain=[min(levels) - 5, max(levels) + 5]),
                axis=alt.Axis(values=levels, format="d")),
        color=alt.Color("Index:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=INDICES, range=[COLOURS[n] for n in INDICES])),
        tooltip=[alt.Tooltip("Date:T", format="%d/%m/%Y"), "Index:N",
                 alt.Tooltip("Weight:Q", format=".0f")],
    )
    st.altair_chart(chart.properties(height=320), use_container_width=True)


def stint_summary(stints: pd.DataFrame) -> pd.DataFrame:
    """Per index and weight: how often, how long, average returns and how often it worked."""
    g = stints.groupby(["Index", "Weight %"])
    out = pd.DataFrame({
        "Times": g.size(),
        "Avg weeks": g["Weeks"].mean(),
        "Longest weeks": g["Weeks"].max(),
        "Total weeks": g["Weeks"].sum(),
        "Avg index return %": g["Index return %"].mean(),
        "Avg excess %": g["Excess %"].mean(),
        "Worked %": g["Worked"].apply(lambda s: s.dropna().astype(float).mean() * 100
                                      if s.notna().any() else float("nan")),
    }).reset_index()
    out["Index"] = pd.Categorical(out["Index"], INDICES)
    return out.sort_values(["Index", "Weight %"], ascending=[True, False])


def gain_colour(v) -> str:
    if pd.isna(v) or v == 0:
        return ""
    return ("background-color: #bbf7d0; color: #14532d" if v > 0
            else "background-color: #fecaca; color: #7f1d1d")


def excess_chart(stints: pd.DataFrame):
    """Average excess return for each weight level, one bar per index."""
    d = stints.groupby(["Weight %", "Index"], as_index=False)["Excess %"].mean()
    d["Weight"] = d["Weight %"].map(lambda w: f"{w:g}%")
    order = [f"{w:g}%" for w in sorted(d["Weight %"].unique(), reverse=True)]
    chart = alt.Chart(d).mark_bar().encode(
        x=alt.X("Weight:N", sort=order, title="Weight held", axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Index:N", sort=INDICES),
        y=alt.Y("Excess %:Q", title="Avg return vs average of 4 (%)"),
        color=alt.Color("Index:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=INDICES, range=[COLOURS[n] for n in INDICES])),
        tooltip=["Index:N", "Weight:N", alt.Tooltip("Excess %:Q", format=".1f")],
    )
    st.altair_chart(chart.properties(height=280), use_container_width=True)


def yearly_chart(yearly: pd.DataFrame, names: list):
    long = yearly[names].reset_index().melt("Year", var_name="Strategy", value_name="Return")
    try:
        chart = alt.Chart(long).mark_bar().encode(
            x=alt.X("Year:O", title=None),
            xOffset="Strategy:N",                      # side-by-side bars need Altair 5 or newer
            y=alt.Y("Return:Q", title="Return %"),
            color=alt.Color("Strategy:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=names,
                                            range=[strategy_colour(n) for n in names])),
            tooltip=["Year:O", "Strategy:N", alt.Tooltip("Return:Q", format=".1f")],
        )
        st.altair_chart(chart.properties(height=320), use_container_width=True)
    except Exception:
        st.info("The yearly bar chart needs Altair 5 or newer (pip install -U altair). "
                "The table below has the same numbers.")


# ---------------------------------------------------------------- page

def render(oldest_first: bool = True) -> None:
    st.title("Portfolio")
    st.caption("What if you had invested using the Signal Dashboard weights (default "
               + scheme_text()
               + ")? Each rebalance date the 4 assets are ranked by the 6 BUY / SELL "
               "votes (AVOID is ignored: each ratio keeps its last BUY or SELL) and the money is "
               "moved to those weights. Long-only, always fully invested.")

    try:
        prices = load_prices()
        data = signal_data()
    except Exception as e:
        st.error(f"Could not load data: {e}")
        return
    tri, tri_err = load_tri()

    data_end = prices["Date"].iloc[-1]
    c1, c2, c3, c4, c9 = st.columns(5)
    start = c1.date_input("Start date", value=date(2018, 4, 1), min_value=date(2008, 1, 1),
                          max_value=data_end.date(), format="DD/MM/YYYY", key="pf_start")
    end = c2.date_input("End date", value=data_end.date(), min_value=date(2008, 1, 1),
                        max_value=data_end.date(), format="DD/MM/YYYY", key="pf_end",
                        help="The backtest stops at the last weekly close on or before this date. "
                             f"Data runs to {data_end:%d/%m/%Y}.")
    amount = c3.number_input("Amount invested (₹)", min_value=1000, value=100000, step=10000,
                             key="pf_amount")
    freq = c4.selectbox("Rebalance", list(FREQ), index=0, key="pf_freq")
    cost_pct = c9.number_input("Cost per trade (%)", min_value=0.0, max_value=5.0, value=0.10,
                               step=0.05, key="pf_cost",
                               help="Charged on every rupee bought or sold when rebalancing.")
    if end <= start:
        st.warning("End date must be after the start date.")
        return
    # keep only the weeks up to the end date: everything below (backtest, benchmarks,
    # weights) then stops there
    prices = prices[prices["Date"] <= pd.Timestamp(end)].reset_index(drop=True)
    if len(prices) < 2:
        st.warning("No price data up to this end date. Pick a later end date.")
        return
    last_day = prices["Date"].iloc[-1]
    c5, c6, c7, c8, c10 = st.columns(5)
    lag = 1 if c5.checkbox("Trade one week after the signal", value=True, key="pf_lag",
                           help="Signals come from a weekly close, so the trade is made at "
                                "the next weekly close.") else 0
    rf = c6.number_input("Risk-free rate for Sharpe (%)", min_value=0.0, max_value=20.0,
                         value=6.0, step=0.5, key="pf_rf") / 100
    log_scale = c7.checkbox("Log scale on growth chart", value=False, key="pf_log")
    options = BENCHMARKS if tri is not None else [b for b in BENCHMARKS if b != TRI_NAME]
    default = [b for b in ["Equal weight", TRI_NAME, "Nifty buy & hold"] if b in options]
    shown = c8.multiselect("Compare with", options, default=default, key="pf_bench")
    scheme = c10.selectbox("Weights", list(WEIGHT_SCHEMES), index=0, key="pf_scheme",
                           help="Weight for the 1st, 2nd, 3rd and 4th ranked asset. "
                                "With 50/30/20 the lowest-ranked asset gets nothing, and with "
                                "65/35 the lowest two get nothing; all 4 are ranked again on "
                                "every check, so they can come back.")
    rank_w = WEIGHT_SCHEMES[scheme]
    if tri is None:
        st.warning(f"Nifty 500 TRI could not be loaded: {tri_err}. Run download_tri.py.")

    bars = rebalance_bars(prices["Date"], pd.Timestamp(start), FREQ[freq])
    targets, table = build_targets(data, prices, bars, lag,
                                   only_on_change=FREQ[freq] == ON_CHANGE, rank_w=rank_w)
    if not targets:
        st.warning("No allocation is possible from this date: the 6 signals need data for all "
                   f"4 assets. Data runs to {data_end:%d/%m/%Y}. Try an earlier start date "
                   "or a later end date.")
        return

    cost = cost_pct / 100
    first = min(targets)
    curves = {}
    curves["Portfolio"], trades = backtest(prices, targets, cost, amount)
    curves["Equal weight"], _ = backtest(prices, dict.fromkeys(targets, EQUAL), cost, amount)
    for n in INDICES:
        hold = {m: float(m == n) for m in INDICES}
        curves[f"{n} buy & hold"], _ = backtest(prices, {first: hold}, cost, amount)
    if tri is not None:
        tri_eq = tri_curve(prices, tri, first, cost, amount)
        if tri_eq is not None:
            curves[TRI_NAME] = tri_eq
        else:
            st.warning("Nifty TRI has no value for the investing start week, so it is left out. "
                       "Pick a later start date.")

    port = curves["Portfolio"]
    if len(port) < 8:
        st.warning("Fewer than 8 weeks between the start and end dates. Pick a wider range.")
        return

    begin = prices["Date"].iloc[first]
    if (begin.date() - start).days > 10:
        st.info(f"Investing starts on {begin:%d/%m/%Y}, the first week where all 6 signals exist.")

    stats = {name: metrics(eq, amount, rf) for name, eq in curves.items()}
    me = stats["Portfolio"]
    # main yardstick: Nifty TRI when available, else Nifty price index
    ref_name = TRI_NAME if TRI_NAME in stats else "Nifty buy & hold"
    ref = stats[ref_name]
    ref_label = "Nifty 500 TRI" if ref_name == TRI_NAME else "Nifty"

    # ---- headline numbers
    m1, m2, m3, m4, m5 = st.columns(5)
    profit = me["Final value"] - amount
    m1.metric("Final value", inr(me["Final value"]),
              f"{'+' if profit >= 0 else '-'}{inr(abs(profit))}")
    m2.metric("Total return", f"{me['Total return %']:.1f}%",
              f"{me['Total return %'] - ref['Total return %']:+.1f}% vs {ref_label}")
    m3.metric("CAGR", f"{me['CAGR %']:.1f}%", f"{me['CAGR %'] - ref['CAGR %']:+.1f}% vs {ref_label}")
    m4.metric("Max drawdown", f"{me['Max drawdown %']:.1f}%",
              f"{me['Max drawdown %'] - ref['Max drawdown %']:+.1f}% vs {ref_label}")
    m5.metric("Sharpe", f"{me['Sharpe']:.2f}", f"{me['Sharpe'] - ref['Sharpe']:+.2f} vs {ref_label}")
    st.caption(f"{begin:%d/%m/%Y} to {port.index[-1]:%d/%m/%Y} ({me['Years']:.1f} years), "
               f"rebalance: {freq.lower()}, {len(trades)} rebalances, "
               f"cost paid {inr(trades['Cost'].sum())}, tax paid {inr(trades['Tax'].sum())}. {tax.TEXT}. Every line shows "
               "what is left after tax if all of it is sold on that day.")

    # ---- growth and drawdown
    names = ["Portfolio"] + [b for b in BENCHMARKS if b in shown and b in curves]
    st.subheader("Growth of your money")
    curve_chart(curves, names, "Value (₹)", log=log_scale)
    st.subheader("Drawdown")
    dd = {n: drawdown(curves[n], amount) for n in names}
    curve_chart(dd, names, "Drawdown %", money=False)

    # ---- comparison table
    st.subheader("Comparison")
    summary = pd.DataFrame(stats).T
    summary.insert(0, "Value", [inr(v) for v in summary["Final value"]])
    summary = summary.drop(columns=["Final value", "Years"])
    num = st.column_config.NumberColumn
    st.dataframe(summary, use_container_width=True, column_config={
        "Value": st.column_config.TextColumn(f"Final value of {inr(amount)}"),
        "Total return %": num(format="%.1f%%"),
        "CAGR %": num(format="%.1f%%"),
        "Volatility %": num(format="%.1f%%"),
        "Max drawdown %": num(format="%.1f%%"),
        "Sharpe": num(format="%.2f"),
        "Calmar": num(format="%.2f", help="CAGR divided by the size of the worst drawdown"),
    })

    # ---- allocation over time
    st.subheader("Weights over time")
    allocation_chart(table, port.index[-1])

    # ---- worm chart: each index's weight over time, and how each stint did
    st.subheader("Worm chart: weight of each index")
    worm_chart(table, port.index[-1], rank_w)
    stints = weight_stints(table, prices, len(prices) - 1)
    if not stints.empty:
        st.caption("Each line is one index; its height is the weight it held. A stint is the "
                   "time an index kept the same weight. Return is the index's own price change "
                   "during the stint; Excess is that minus the average of all 4 indices over the "
                   "same weeks. The signal 'worked' when a bigger-than-equal weight beat the "
                   "average, or a smaller one lagged it.")
        excess_chart(stints)
        pct_cols = ["Avg index return %", "Avg excess %", "Worked %"]
        st.dataframe(stint_summary(stints).style.format("{:.1f}", subset=pct_cols + ["Avg weeks"])
                     .format("{:g}%", subset=["Weight %"])
                     .map(gain_colour, subset=["Avg excess %"]),
                     hide_index=True, use_container_width=True)
        with st.expander(f"Every stint ({len(stints)})"):
            show = stints.copy()
            show["Index"] = pd.Categorical(show["Index"], INDICES)
            show = show.sort_values(["From", "Index"], ascending=[oldest_first, True])
            show["Worked"] = show["Worked"].map({True: "Yes", False: "No"}).fillna("—")
            st.dataframe(show.style.format("{:.1f}", subset=["Index return %", "Avg of 4 %",
                                                             "Excess %"])
                         .format("{:g}%", subset=["Weight %"])
                         .map(gain_colour, subset=["Excess %"]),
                         hide_index=True, use_container_width=True,
                         column_config={"From": st.column_config.DateColumn(format="DD/MM/YYYY"),
                                        "To": st.column_config.DateColumn(format="DD/MM/YYYY")})

    # ---- calendar-year returns
    st.subheader("Calendar-year returns")
    yearly = yearly_returns({n: curves[n] for n in ["Portfolio", *BENCHMARKS] if n in curves},
                            amount)
    yearly_chart(yearly, names)
    st.dataframe(yearly.sort_index(ascending=oldest_first), use_container_width=True,
                 column_config={c: num(format="%.1f%%") for c in yearly.columns})
    st.caption("The first and last year are part years (start date and latest week).")

    # ---- what to hold now
    st.subheader("Weights today" if last_day == data_end else f"Weights on {last_day:%d/%m/%Y}")
    now_signals, now_used = signals_for(data, last_day)
    if all(now_signals.values()):
        pct = rank_weights(scores(now_signals), rank_w)
        row = {"Date": f"{last_day:%d/%m/%Y}",
               "Signal week": f"{now_used - pd.Timedelta(days=now_used.weekday()):%d/%m/%Y}"}
        row.update({RATIOS[t][0]: label(s) for t, s in now_signals.items()})
        row.update(weights(now_signals, rank_w))
        st.dataframe(pd.DataFrame([row]).style.map(colour, subset=INDICES)
                     .map(signal_colour, subset=SIGNAL_COLS),
                     hide_index=True, use_container_width=True)
        split = pd.DataFrame({"Asset": INDICES,
                              "Weight %": [pct[n] for n in INDICES],
                              f"Amount of {inr(amount)}": [inr(amount * pct[n] / 100)
                                                           for n in INDICES]})
        st.dataframe(split, hide_index=True, use_container_width=True,
                     column_config={"Weight %": num(format="%.1f%%")})
    else:
        st.info("Not all 6 signals have data for the latest week.")

    # ---- every rebalance
    st.subheader("Every rebalance")
    log = table.merge(trades, left_on="_bar", right_index=True).drop(columns="_bar")
    log["Cost"], log["Tax"] = log["Cost"].map(inr), log["Tax"].map(inr)
    log["Value after"] = log["Value after"].map(inr)
    log = log.rename(columns={"Cost": "Cost (₹)", "Tax": "Tax (₹)", "Value after": "Portfolio value (₹)"})
    log = log.sort_values("Trade date", ascending=oldest_first)
    st.dataframe(
        log.style.map(signal_colour, subset=SIGNAL_COLS), hide_index=True,
        use_container_width=True, height=420,
        column_config={
            "Trade date": st.column_config.DateColumn(format="DD/MM/YYYY"),
            "Signal week": st.column_config.DateColumn(format="DD/MM/YYYY"),
            **{f"{n} %": num(format="%.1f%%") for n in INDICES},
            "Traded % of portfolio": num(format="%.1f%%"),
        })

    with st.expander("Assumptions and limits (read before trusting the numbers)"):
        st.markdown(
            "- **The signals look at the whole history.** The regression line and channel in "
            "every ratio are fitted on all weeks, including weeks after each rebalance date, and "
            "the buy / sell thresholds were chosen by looking at this same data. This flatters "
            "the backtest. Live results will usually be worse.\n"
            "- **Prices are index levels.** Nifty 100, Midcap 100 and Smallcap 100 exclude "
            "dividends. GOLDBEES is a traded ETF price. Slippage and the ETF's expense "
            "ratio beyond what the price already shows are not counted.\n"
            f"- **{tax.TEXT}.** Oldest units are sold first. Losses do not lower the tax on other gains, and the "
            "yearly tax-free amount, cess and surcharge are not counted.\n"
            "- **Nifty 500 TRI includes dividends, the portfolio's equity assets do not.** So "
            "the TRI benchmark has a built-in head start of roughly the dividend yield per year. "
            "It also covers the Nifty 500 universe, not Nifty 100. "
            "It is a benchmark only, the portfolio cannot hold it. It is bought on the same "
            "day as the portfolio's first purchase and pays the same entry cost.\n"
            "- **Weekly data.** Trades happen at weekly closes. Drawdowns inside a week are not "
            "seen.\n"
            "- **Costs** are the percentage you set, charged on every rupee bought or sold, "
            "including the first purchase.\n"
            "- **Ties** (equal vote scores) are ranked by `TIE_ORDER` in dashboard.py, so the "
            "weights always add up to exactly 100 (one asset is left out with "
            "50 / 30 / 20, two with 65 / 35). The order is arbitrary, so it "
            "decides who gets the bigger slice whenever scores are equal.\n"
            "- **Not advice.** This replays past data. It does not predict what will happen.")


if __name__ == "__main__":
    st.set_page_config(page_title="Portfolio", layout="wide")
    render()