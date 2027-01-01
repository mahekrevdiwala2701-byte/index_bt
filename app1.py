"""Client dashboard: pick dates and weights, press the button, see the MF portfolio result.

Run with:  streamlit run app.py   (or double-click run_dashboard.bat)

The internal tabs are in admin_app.py. The "Admin app" button opens them in the same window.
The "Client app" button opens app.py in the same window, or goes back to it if app.py opened this page.
If admin_password is set in the Streamlit secrets, that password is always asked for. If it is not set,
the internal tabs open only on this computer (localhost), never online. All portfolio rules
come from the existing backend (mf_portfolio.py, mf_zone.py, dashboard.py); the results from portfolio_data.py.
"""
import hmac
import logging
import runpy
import time
from pathlib import Path
from urllib.parse import urlsplit

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

if st.session_state.get("open_admin"):              # set only by admin_gate() below
    runpy.run_path(str(Path(__file__).with_name("admin_app.py")))
    st.stop()


def close_client():
    for k in ("open_client", "ask_admin"):
        st.session_state.pop(k, None)


if st.session_state.get("open_client"):             # set by the "Client app" button in main()
    runpy.run_path(str(Path(__file__).with_name("app.py")))
    st.columns([5, 2, 5])[1].button("Back to app1", on_click=close_client, width="stretch")
    st.stop()

st.set_page_config(page_title="Mutual Fund Portfolio", page_icon="📈", layout="wide",
                   initial_sidebar_state="collapsed")

import mf_portfolio as mfp  # noqa: E402
import mf_zone  # noqa: E402
import tax  # noqa: E402
from dashboard import INDICES, WEIGHT_SCHEMES  # noqa: E402
from portfolio import drawdown, inr, yearly_returns  # noqa: E402
from portfolio_data import (AMOUNT, BENCH, COST, DOUBLE_LINES, FUND, INDEX, MIN_DOUBLED, MULTIPLE,  # noqa: E402
                            ONLY_KNOWN_DATA, OURS, RISK_FREE, calculate, inputs)

# ---------------------------------------------------------------- settings (not shown to the client)

MIN_DAYS = 365              # yearly figures mean little on a shorter period

COLOURS = {FUND: "#257de0", INDEX: "#f47230", BENCH: "#8b95a5",
           "Nifty 100 TRI": "#12a594", "Midcap 100 TRI": "#6e3fc0", "Smallcap 100 TRI": "#d6409f"}
COLOURS |= {OURS: COLOURS[INDEX], "Gold": "#b58900"}
EVERY_YEAR = "Every year"   # first choice in the doubling section: all start years in one chart
ASSET = {"Nifty": "Large Cap", "Midcap": "Mid Cap", "Smallcap": "Small Cap", "Gold": "Gold"}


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
               "It and gold use weekly values, the TRI indices use every trading day. Doubled = after tax.")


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


def fund_tables(held: pd.DataFrame, trades: pd.DataFrame, rank_w: tuple):
    """The part of every fund held now, and every trade with its reason."""
    split = "; ".join(f"{w}% = {' + '.join(f'{p}%' for p in mfp.parts_of(w / 100))}" for w in rank_w if w)
    st.caption(f"Each weight is split between different funds: {split}. The best-ranked fund gets the first part. "
               "Gold is one holding.")
    num, day = st.column_config.NumberColumn, st.column_config.DateColumn
    h = held.assign(Asset=held["Index"].map(ASSET), Fund=held["Scheme"].map(fund_name))
    st.dataframe(h[["Asset", "Fund", "Part %", "Weight %", "Bought on", "Return %"]], hide_index=True, width="stretch",
                 column_config={"Part %": num("Part bought", format="%d%%"), "Weight %": num("Weight now", format="%.1f%%"),
                                "Bought on": day(format="DD/MM/YYYY"), "Return %": num("Return", format="%.1f%%")})
    with st.expander(f"Every fund bought and sold ({len(trades)} trades)"):
        t = trades.iloc[::-1]
        t = t.assign(Asset=t["Index"].map(ASSET), Fund=t["Scheme"].map(fund_name))
        st.dataframe(t[["Date", "Action", "Asset", "Fund", "Part %", "Amount", "Bought on", "Return %", "Held for", "Tax", "Reason"]],
                     hide_index=True, width="stretch", height=420, column_config={
                         "Date": day(format="DD/MM/YYYY"), "Bought on": day(format="DD/MM/YYYY"),
                         "Part %": num("Part", format="%d%%"), "Amount": num("Amount (₹)", format="%.0f"),
                         "Return %": num("Return", format="%.1f%%"), "Tax": num("Tax (₹)", format="%.0f")})
        st.caption(f"Tax paid on all sales: {inr(trades['Tax'].sum())}. {tax.TEXT}.")


# ---------------------------------------------------------------- page

def show(res: dict, scheme: str, rank_w: tuple) -> None:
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
               "The TRI lines put all the money in that one index on the first day and hold it. "
               f"{tax.TEXT}, on the day of the sale. Every line shows what is left after tax if all of it is sold on that day.")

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
    fund_tables(held, res["trades"], rank_w)

    known = ("Signals and fund scores use only data available on each date; ties between equal scores are "
             "settled by today's fund size." if ONLY_KNOWN_DATA else
             "Signals and fund scores are fitted on the full period, including data from after each decision date, "
             "which makes the result look better.")
    cost = "Transaction costs" if COST == 0 else f"A cost of {COST:.2%} per trade is included. Other costs"
    st.divider()
    st.caption(
        f"**About these numbers.** This is a back-test on past data, not the record of a real account. {known} "
        "Fund values are actual regular-plan NAVs, after fund expenses. "
        f"{cost} and exit load are not deducted, and would lower the result. {tax.TEXT}; the yearly tax-free amount, "
        "cess and surcharge are not counted. "
        "Only funds that exist today are included, which can flatter past results. "
        f"{BENCH} includes dividends. Risk-free rate {RISK_FREE:.0%}. "
        "Past performance does not guarantee future returns.")


def main() -> None:
    st.html("<style>[data-testid='stToolbar'],[data-testid='stDecoration'],footer{display:none}"
            ".block-container{max-width:1240px;padding-top:4.5rem}</style>")
    title, client, button = st.columns([4, 1, 1], vertical_alignment="center")
    title.title("Mutual Fund Portfolio")
    if client.button("Client app", width="stretch"):
        if not st.session_state.pop("open_app1", None):          # app.py opened this page: just go back to it
            st.session_state["open_client"] = True
        st.session_state.pop("ask_admin", None)
        st.rerun()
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
    show(res, scheme, WEIGHT_SCHEMES[names[scheme]])


main()