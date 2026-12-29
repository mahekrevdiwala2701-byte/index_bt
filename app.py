"""Client dashboard: pick dates and weights, press the button, see the MF portfolio result.

Run with:  streamlit run app.py   (or double-click run_dashboard.bat)

The internal tabs are in admin_app.py. The "Admin app" button opens them in the same window.
If admin_password is set in the Streamlit secrets, that password is always asked for. If it is not set,
the internal tabs open only on this computer (localhost), never online. All portfolio rules
come from the existing backend (mf_portfolio.py, mf_zone.py, dashboard.py); nothing is copied here.
"""
import hmac
import logging
import runpy
import time
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

if st.session_state.get("open_admin"):              # set only by admin_gate() below
    runpy.run_path(str(Path(__file__).with_name("admin_app.py")))
    st.stop()

st.set_page_config(page_title="Mutual Fund Portfolio", page_icon="📈", layout="wide",
                   initial_sidebar_state="collapsed")

import mf_portfolio as mfp  # noqa: E402
import mf_zone  # noqa: E402
from common import CHANNEL_WIDTH, WEEKS_1Y, make_signal  # noqa: E402
from dashboard import INDICES, WEIGHT_SCHEMES  # noqa: E402
from portfolio import (TRI_FILE, WEEKS_PER_YEAR, build_targets, drawdown, inr, load_tri, metrics,  # noqa: E402
                       rebalance_bars, tri_curve, yearly_returns)

# ---------------------------------------------------------------- settings (not shown to the client)

# True  = every decision uses only what was known on that date. Safe to show to a client.
# False = the default settings of the MF Portfolio tab, which also use later data, so results
#         look better than anyone could have got. The page then says so.
ONLY_KNOWN_DATA = False

AMOUNT = 100_000            # ₹ invested on the start date
COST = 0.0                  # share of every rupee bought or sold, e.g. 0.001 = 0.1%
RISK_FREE = 0.06            # used by Sharpe, Sortino and alpha
LAG = 1                     # trade one week after the signal, as in the backend
MIN_DAYS = 365              # yearly figures mean little on a shorter period

FUND, INDEX, BENCH = "MF portfolio", "Index only", "Nifty 500 TRI"
# other total return indices on the growth chart and in the table: name -> index in the backend
TRI_LINES = {"Nifty 100 TRI": "Nifty", "Midcap 100 TRI": "Midcap", "Smallcap 100 TRI": "Smallcap"}
COLOURS = {FUND: "#257de0", INDEX: "#f47230", BENCH: "#8b95a5",
           "Nifty 100 TRI": "#12a594", "Midcap 100 TRI": "#6e3fc0", "Smallcap 100 TRI": "#d6409f"}
# doubling rule, same as the "Nifty TRI Doubling Comparison" sheet
MULTIPLE = 2.0              # 2 = double
MIN_DOUBLED = 0.95          # below this share of start dates doubled, a figure is not final
OURS = "Our portfolio"      # the INDEX line: the indices and gold, held by the signals
DOUBLE_LINES = [OURS, *TRI_LINES, "Gold"]
COLOURS |= {OURS: COLOURS[INDEX], "Gold": "#b58900"}
EVERY_YEAR = "Every year"   # first choice in the doubling section: all start years in one chart
ASSET = {"Nifty": "Large Cap", "Midcap": "Mid Cap", "Smallcap": "Small Cap", "Gold": "Gold"}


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


def days_to_double(s: pd.Series) -> pd.Series:
    """For every start date: calendar days until the first later date on which the value is MULTIPLE times
    the start value. NaN = not reached yet."""
    v, day = s.to_numpy(float), s.index.to_numpy()
    out = np.full(len(v), np.nan)
    for i in range(len(v) - 1):
        hit = v[i + 1:] >= MULTIPLE * v[i]
        j = hit.argmax()
        if hit[j]:
            out[i] = (day[i + 1 + j] - day[i]) / np.timedelta64(1, "D")
    return pd.Series(out, index=s.index)


def doubling_by_year(lines: dict) -> pd.DataFrame:
    """One row per line and start year: average years to double (only starts that did) and share doubled."""
    rows = []
    for name, s in lines.items():
        days = days_to_double(s)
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
    eq, _, held = mfp.run(px, targets, mfp.zone_picker(basis, (start, end)), COST, AMOUNT)
    index_eq = mfp.run(px, targets, mfp.index_picker, COST, AMOUNT, yearly_switch=False)[0]
    tri, error = load_tri()
    bench = None if tri is None else tri_curve(prices, tri, min(targets), COST, AMOUNT)
    curves = {FUND: eq, INDEX: index_eq, BENCH: bench}
    for name, index in TRI_LINES.items():               # same money, bought once on the first day and held
        curves[name] = tri_curve(prices, weekly_tri(index), min(targets), COST, AMOUNT)
    if any(c is None or c.isna().any() for c in curves.values()):
        raise ValueError(f"missing prices or benchmark ({error})")
    # the TRI files have every trading day; the portfolio and gold have one value a week
    first, last = eq.index[0], eq.index[-1]
    double = {OURS: index_eq, **{n: daily_tri(i).loc[first:last] for n, i in TRI_LINES.items()},
              "Gold": prices.set_index("Date")["Gold"].astype(float).loc[first:last]}
    return {"curves": curves, "held": held, "ratios": ratios(curves), "doubling": doubling_by_year(double)}


# ---------------------------------------------------------------- charts

def colour_by_line(names):
    return alt.Color("Line:N", title=None, legend=alt.Legend(orient="top"),
                     scale=alt.Scale(domain=list(names), range=[COLOURS[n] for n in names]))


def line_chart(curves: dict, axis: alt.Axis, text, height: int):
    """Lines with one tooltip that shows every value of the week."""
    wide = pd.DataFrame(curves).rename_axis("Date").reset_index()
    long = wide.melt("Date", list(curves)[::-1], var_name="Line", value_name="Value")   # portfolio drawn on top
    for n in curves:
        wide[n] = wide[n].map(text)
    x = alt.X("Date:T", title=None, axis=alt.Axis(grid=False))
    lines = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=x, y=alt.Y("Value:Q", title=None, axis=axis),
        color=colour_by_line(curves))
    near = alt.selection_point(nearest=True, on="pointerover", fields=["Date"], empty=False, clear="pointerout")
    rule = alt.Chart(wide).mark_rule(color="#8b95a5").encode(
        x=x, opacity=alt.condition(near, alt.value(0.7), alt.value(0)),
        tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"),
                 *[alt.Tooltip(f"{n}:N") for n in curves]]).add_params(near)
    st.altair_chart((lines + rule).properties(height=height), width="stretch")


def yearly_chart(yearly: pd.DataFrame):
    long = yearly.reset_index().melt("Year", var_name="Line", value_name="Return")
    st.altair_chart(alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Year:O", title=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Line:N", sort=list(COLOURS)),
        y=alt.Y("Return:Q", title=None, axis=alt.Axis(format=".0%", tickCount=5)),
        color=colour_by_line(yearly.columns),
        tooltip=["Year:O", alt.Tooltip("Line:N", title="Series"), alt.Tooltip("Return:Q", format=".1%")],
    ).properties(height=300), width="stretch")


def every_year_chart(years: pd.DataFrame, share: pd.DataFrame):
    """All start years in one chart: a group of bars per year, one bar per line. Light = not final, no bar = not yet."""
    long = years.reset_index().melt("Year", var_name="Line", value_name="Years")
    long["Share"] = share.reset_index().melt("Year", value_name="Share")["Share"]
    long = long[long["Share"] > 0]
    long["Final"] = long["Share"] >= MIN_DOUBLED
    st.altair_chart(alt.Chart(long).mark_bar(cornerRadiusEnd=2).encode(
        x=alt.X("Year:O", title="Year the money was invested", axis=alt.Axis(labelAngle=0),
                scale=alt.Scale(paddingInner=0.25)),
        xOffset=alt.XOffset("Line:N", sort=list(years.columns), scale=alt.Scale(paddingInner=0.1)),
        y=alt.Y("Years:Q", title="Years to double", axis=alt.Axis(tickCount=5)),
        color=colour_by_line(years.columns),
        opacity=alt.condition("datum.Final", alt.value(1), alt.value(0.35)),
        tooltip=[alt.Tooltip("Year:O", title="Invested in"), alt.Tooltip("Line:N", title="Series"),
                 alt.Tooltip("Years:Q", title="Years to double", format=".1f"),
                 alt.Tooltip("Share:Q", title="Start dates doubled", format=".0%")],
    ).properties(height=380), width="stretch")
    notes = ["Shorter bar = money doubled faster."]
    if not long["Final"].all():
        notes.append("A light bar is not final: some start dates of that year have not doubled yet, "
                     "so the final figure is likely to be longer.")
    if (share == 0).any().any():
        notes.append("No bar = nothing has doubled yet.")
    st.caption(" ".join(notes))


def one_year_chart(years: pd.DataFrame, share: pd.DataFrame, pick: str, full: pd.DataFrame, average: str | None):
    """One start year, or the average of the complete ones: one bar per line, fastest on top."""
    names = list(years.columns)
    if pick == average:
        value, done = full.mean(), pd.Series(1.0, index=names)
    else:
        value, done = years.loc[int(pick)], share.loc[int(pick)]

    def label(n):
        if done[n] == 0:
            return "Not doubled yet"
        return f"{value[n]:.1f} years" + ("" if done[n] == 1 else f" ({int(done[n] * 100)}% of start dates doubled)")

    b = pd.DataFrame({"Line": names, "Years": [0 if done[n] == 0 else value[n] for n in names],
                      "Label": [label(n) for n in names], "Ours": [n == OURS for n in names],
                      "Final": [done[n] >= MIN_DOUBLED for n in names]})
    # finished ones first, fastest on top; then the unfinished ones; "not yet" last
    b["Order"] = [(not f, y == 0, y) for f, y in zip(b["Final"], b["Years"])]
    b = b.sort_values("Order").drop(columns="Order")
    base = alt.Chart(b).encode(
        y=alt.Y("Line:N", title=None, sort=list(b["Line"]), axis=alt.Axis(labelFontSize=14, labelLimit=200)),
        x=alt.X("Years:Q", axis=None, scale=alt.Scale(domain=[0, b["Years"].max() * 1.35])))
    bars = base.mark_bar(cornerRadiusEnd=4, height=26).encode(
        color=alt.condition("datum.Ours", alt.value(COLOURS[INDEX]), alt.value("#94a3b8")),
        opacity=alt.condition("datum.Final", alt.value(1), alt.value(0.4)))
    text = base.mark_text(align="left", dx=8, fontSize=14, color="#334155").encode(text="Label:N")
    st.altair_chart((bars + text).properties(height=230), width="stretch")
    st.caption("Shorter bar = money doubled faster." + ("" if b["Final"].all() else
               " A light bar is not final: some start dates of that year have not doubled yet."))


@st.fragment                                    # choosing a year does not rerun the rest of the page
def doubling_section(d: pd.DataFrame):
    st.markdown("#### How many years to double the money?")
    names = DOUBLE_LINES
    years = d.pivot(index="Year", columns="Line", values="Years")[names]
    share = d.pivot(index="Year", columns="Line", values="Share")[names]
    if not (share > 0).any().any():
        st.info("The chosen period is too short: nothing has doubled yet.")
        return

    # the average uses only start years that are complete for every line, so all lines are compared fairly
    full = years[(share == 1).all(axis=1)]
    average = f"Average of {full.index.min()} to {full.index.max()}" if len(full) else None
    options = [EVERY_YEAR] + ([average] if average else [])
    options += [str(y) for y in years.index if (share.loc[y] > 0).any()]
    pick = st.selectbox("Money invested in", options, width=260)
    if pick == EVERY_YEAR:
        every_year_chart(years, share)
    else:
        one_year_chart(years, share, pick, full, average)

    with st.expander("See the numbers"):
        def cell(y, n):
            if share.loc[y, n] == 0:
                return "Not yet"
            return f"{years.loc[y, n]:.1f}" + ("" if share.loc[y, n] >= MIN_DOUBLED else "*")

        table = pd.DataFrame([{n: cell(y, n) for n in names} for y in years.index],
                             index=pd.Index(years.index.astype(str), name="Start year"))
        best = years.where(share >= MIN_DOUBLED).eq(years.where(share >= MIN_DOUBLED).min(axis=1), axis=0).to_numpy()
        st.table(table.style.apply(lambda _: np.where(best, "background-color:#dcfce7; font-weight:600", ""), axis=None))
        st.caption(f"Years to double. Green = fastest that year. * = not final: under {MIN_DOUBLED:.0%} of the start "
                   "dates have doubled so far, so it is not compared.")
    st.caption(f"Each date in a year is a separate start, and the figure is their average time to reach {MULTIPLE:g} times "
               f"the start value. {OURS} is the \"{INDEX}\" line above: indices and gold bought by the signals. "
               "It and gold use weekly values, the TRI indices use every trading day.")


def admin_password() -> str:
    try:
        return str(st.secrets["admin_password"]).strip()
    except Exception:                                           # noqa: BLE001  no secrets file, or no such line
        return ""


def admin_gate():
    """Open the internal tabs, after the password if one is set."""
    password = admin_password()
    if not password:
        # The browser reports this address, so it only decides while no password is set.
        if urlsplit(st.context.url or "").hostname in ("localhost", "127.0.0.1", "::1"):
            st.session_state["open_admin"] = True
            st.rerun()
        st.warning('The admin password is not set yet. In Streamlit, open Manage app > Settings > Secrets and add: '
                   'admin_password = "your password"')
        return
    with st.form("admin_login"):
        typed = st.text_input("Admin password", type="password")
        if st.form_submit_button("Open admin app", type="primary"):
            if hmac.compare_digest(typed.encode(), password.encode()):
                st.session_state["open_admin"] = True
                st.rerun()
            time.sleep(1)                                       # slows down guessing
            st.error("Wrong password.")


def fund_name(name: str) -> str:
    """'BANK OF INDIA LARGE CAP FUND' -> 'Bank of India Large Cap Fund'; short names like HDFC stay."""
    if name == mfp.GOLD:
        return "Gold ETF (GOLDBEES)"
    name = name.split(" (")[0]
    if name.isupper():
        keep = {"SBI", "BNP", "OF", "HDFC", "UTI", "ITI", "DSP", "LIC", "MF", "TRUSTMF"}
        name = " ".join(w if w in keep else w.capitalize() for w in name.split()).replace(" OF ", " of ")
    return name


def holdings_chart(held: pd.DataFrame):
    h = held.assign(Asset=held["Index"].map(ASSET), Share=held["Weight %"] / 100)
    h["Fund"] = h["Scheme"].map(fund_name)
    h = h.groupby(["Asset", "Fund"], as_index=False)["Share"].sum()
    base = alt.Chart(h).encode(
        y=alt.Y("Fund:N", title=None, sort="-x", axis=alt.Axis(labelLimit=330)),
        x=alt.X("Share:Q", axis=None, scale=alt.Scale(domain=[0, h["Share"].max() * 1.15])),
        tooltip=["Fund:N", "Asset:N", alt.Tooltip("Share:Q", format=".1%")])
    text = base.mark_text(align="left", dx=6, color="#8b95a5", fontSize=13).encode(text=alt.Text("Share:Q", format=".1%"))
    st.altair_chart((base.mark_bar(color=COLOURS[FUND], cornerRadiusEnd=3, size=18) + text)
                    .properties(height=max(300, 34 * len(h))), width="stretch")
    mix = h.groupby("Asset")["Share"].sum()
    st.caption(" · ".join(f"{ASSET[n]} {mix[ASSET[n]]:.0%}" for n in INDICES if ASSET[n] in mix))


# ---------------------------------------------------------------- page

def show(res: dict, scheme: str) -> None:
    curves, held, stats = res["curves"], res["held"], res["ratios"]
    main_lines = {n: curves[n] for n in (FUND, INDEX, BENCH)}   # the smaller charts stay readable with 3 lines
    me, idx, ref = stats[FUND], stats[INDEX], stats[BENCH]
    eq = curves[FUND]
    st.markdown(f"### {inr(AMOUNT)} would have become {inr(me['Final value'])}")
    st.caption(f"Back-tested result, {eq.index[0]:%d %b %Y} to {eq.index[-1]:%d %b %Y} ({me['Years']:.1f} years), "
               f"weights {scheme}. The same money in the index only: {inr(idx['Final value'])}; "
               f"in {BENCH}: {inr(ref['Final value'])}.")
    if not ONLY_KNOWN_DATA:
        st.caption("The model is fitted on the full period, so it uses some data from after each decision date. "
                   "An investor at the time could not have achieved this exact result.")

    k = st.columns(5)
    k[0].metric("CAGR", f"{me['CAGR %']:.1f}%", f"{me['CAGR %'] - ref['CAGR %']:+.1f} pts vs Nifty 500", border=True)
    k[1].metric("Total return", f"{me['Total return %']:.0f}%", f"Nifty 500: {ref['Total return %']:.0f}%",
                delta_color="off", delta_arrow="off", border=True)
    k[2].metric("Alpha (yearly)", f"{me['Alpha %']:+.1f}%", f"Beta {me['Beta']:.2f}",
                delta_color="off", delta_arrow="off", border=True)
    k[3].metric("Biggest fall", f"{me['Max drawdown %']:.1f}%", f"Nifty 500: {ref['Max drawdown %']:.1f}%",
                delta_color="off", delta_arrow="off", border=True)
    k[4].metric("Sharpe ratio", f"{me['Sharpe'] + 0:.2f}", f"Nifty 500: {ref['Sharpe']:.2f}",
                delta_color="off", delta_arrow="off", border=True)

    st.markdown(f"#### Growth of {inr(AMOUNT)}")
    line_chart(curves, alt.Axis(tickCount=5, labelExpr="'₹' + format(datum.value / 100000, '~g') + ' lakh'"), inr, 380)

    cols = [("CAGR", "CAGR %", "{:.1f}%"), ("Total return", "Total return %", "{:.1f}%"),
            ("Volatility", "Volatility %", "{:.1f}%"), ("Biggest fall", "Max drawdown %", "{:.1f}%"),
            ("Alpha", "Alpha %", "{:+.1f}%"), ("Beta", "Beta", "{:.2f}"), ("Sharpe", "Sharpe", "{:.2f}"),
            ("Sortino", "Sortino", "{:.2f}"), ("Calmar", "Calmar", "{:.2f}"),
            ("Information ratio", "Information ratio", "{:.2f}")]
    st.table(pd.DataFrame([{"Final value": inr(m["Final value"])}
                           | {name: f.format(m[key]) if pd.notna(m.get(key)) else "—" for name, key, f in cols}
                           for m in stats.values()], index=list(stats)))
    st.caption(f"{INDEX} uses the same weights and dates, but buys the Nifty 100, Midcap 100 and Smallcap 100 "
               "indices (dividends included) and gold instead of funds. "
               "The TRI lines put all the money in that one index on the first day and hold it.")

    doubling_section(res["doubling"])

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Return in each year")
        yearly_chart(yearly_returns(main_lines, AMOUNT) / 100)
        st.caption("The first and last years may be part years.")
    with right:
        st.markdown("#### Fall from the previous high")
        line_chart({n: drawdown(s, AMOUNT) / 100 for n, s in main_lines.items()},
                   alt.Axis(tickCount=5, format=".0%"), "{:.1%}".format, 300)

    st.markdown(f"#### Funds held on {eq.index[-1]:%d %b %Y}")
    holdings_chart(held)

    known = ("Signals and fund scores use only data available on each date; ties between equal scores are "
             "settled by today's fund size." if ONLY_KNOWN_DATA else
             "Signals and fund scores are fitted on the full period, including data from after each decision date, "
             "which makes the result look better.")
    cost = "Transaction costs" if COST == 0 else f"A cost of {COST:.2%} per trade is included. Other costs"
    st.divider()
    st.caption(
        f"**About these numbers.** This is a back-test on past data, not the record of a real account. {known} "
        "Fund values are actual regular-plan NAVs, after fund expenses. "
        f"{cost}, exit load and tax are not deducted, and would lower the result. "
        "Only funds that exist today are included, which can flatter past results. "
        f"{BENCH} includes dividends. Risk-free rate {RISK_FREE:.0%}. "
        "Past performance does not guarantee future returns.")


def main() -> None:
    st.html("<style>[data-testid='stToolbar'],[data-testid='stDecoration'],footer{display:none}"
            ".block-container{max-width:1240px;padding-top:4.5rem}</style>")
    title, button = st.columns([5, 1], vertical_alignment="center")
    title.title("Mutual Fund Portfolio")
    if button.button("Admin app", width="stretch"):
        st.session_state["ask_admin"] = True
    if st.session_state.get("ask_admin"):
        admin_gate()
        st.stop()
    try:
        with st.spinner("Loading the latest data..."):
            prices, _ = inputs()
            last = min(prices["Date"].iloc[-1].date(), mf_zone.last_ir_day())
    except Exception:                                            # noqa: BLE001
        logging.exception("client dashboard: data could not be loaded")
        st.error("The latest data could not be loaded. Please try again in a few minutes.")
        return

    with st.form("choose"):
        c1, c2, c3, c4 = st.columns([1, 1, 1.2, 1], vertical_alignment="bottom")
        start = c1.date_input("Start date", mfp.HISTORY_START, min_value=mfp.HISTORY_START, max_value=last,
                              format="DD/MM/YYYY")
        end = c2.date_input("End date", last, min_value=mfp.HISTORY_START, max_value=last, format="DD/MM/YYYY")
        names = {name.split(" (")[0]: name for name in WEIGHT_SCHEMES}
        scheme = c3.selectbox("Weights (%)", list(names))
        if c4.form_submit_button("Show portfolio", type="primary", width="stretch"):
            st.session_state["choice"] = (start, end, scheme)

    if "choice" not in st.session_state:
        st.info("Choose the dates and weights, then press **Show portfolio**.")
        return
    start, end, scheme = st.session_state["choice"]
    if (end - start).days < MIN_DAYS:
        st.warning("Please choose an end date at least 1 year after the start date.")
        return
    try:
        with st.spinner("Calculating the portfolio..."):
            res = calculate(start, end, WEIGHT_SCHEMES[names[scheme]], mf_zone.data_stamp())
    except Exception:                                            # noqa: BLE001
        logging.exception("client dashboard: %s to %s, %s", start, end, scheme)
        st.error("The portfolio could not be calculated for these dates. Please try other dates.")
        return
    show(res, scheme)


main()