"""MF Strategy dashboard: CAP allocation (Signal Dashboard) + zone-based scheme picking.

Inside the app:   app.py imports this file and calls render()
On its own:       streamlit run mf_dashboard.py

Pick a start and end date, press Run. Everything is loaded live (index sheets + IR Google Sheets).
"""
import importlib.util
import sys
from datetime import date
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


def _load_engine():
    """Load mf_engine.py from the main folder OR the src folder (without running src/__init__.py)."""
    here = Path(__file__).resolve().parent
    for path in (here / "mf_engine.py", here / "src" / "mf_engine.py"):
        if path.exists():
            spec = importlib.util.spec_from_file_location("mf_engine", path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["mf_engine"] = mod
            spec.loader.exec_module(mod)
            return mod
    raise ModuleNotFoundError(f"mf_engine.py not found in {here} or {here / 'src'}")


eng = _load_engine()

RATING_CSS = {"Overweight": "background-color:#bbf7d0;color:#14532d",
              "Moderate": "background-color:#fef08a;color:#713f12",
              "Underweight": "background-color:#fecaca;color:#7f1d1d"}


def inr(x) -> str:
    if pd.isna(x):
        return "—"
    x = round(float(x))
    s, neg = str(abs(x)), x < 0
    if len(s) > 3:                       # Indian grouping 12,34,567
        head, tail = s[:-3], s[-3:]
        head = ",".join([head[max(i - 2, 0):i] for i in range(len(head), 0, -2)][::-1])
        s = f"{head},{tail}"
    return ("-₹" if neg else "₹") + s


def pct(x) -> str:
    return "—" if pd.isna(x) else f"{x * 100:.2f}%"


@st.cache_data(show_spinner="Downloading scheme NAV + IR from the IR Google Sheets (first time ~1 min)…",
               ttl=eng.CACHE_HOURS * 3600)
def _load_schemes(force_token: int):
    out, errs = {}, {}
    for cap in eng.CAPS:
        frames, e = eng.load_category(cap, force=force_token > 0)
        out[cap], errs[cap] = frames, e
    return out, errs


@st.cache_data(show_spinner="Building the yearly Overweight / Underweight allocation…", ttl=300)
def _allocation(start, end, hindsight):
    return eng.cap_allocation(pd.Timestamp(start), pd.Timestamp(end), hindsight)


@st.cache_data(show_spinner="Running the backtest…")
def _run(start, end, capital, max_n, hindsight, sigma_mode, force_token):
    data, _ = _load_schemes(force_token)
    alloc = _allocation(start, end, hindsight)
    return eng.run(start, end, capital, max_n, hindsight, sigma_mode, data=data, allocation=alloc)


def render(oldest_first: bool = True) -> None:
    st.subheader("MF Strategy — yearly CAP allocation + zone-based scheme picking")

    with st.form("mf_strategy_form"):
        c1, c2, c3, c4 = st.columns(4)
        start = c1.date_input("Start date", date(2018, 4, 1), min_value=date(2008, 1, 1),
                              max_value=date.today(), format="DD/MM/YYYY", key="mfs_start")
        end = c2.date_input("End date", date.today(), min_value=date(2009, 1, 1),
                            max_value=date.today(), format="DD/MM/YYYY", key="mfs_end")
        capital = c3.number_input("Invest (₹)", 10_000, 100_000_000, 1_000_000, step=100_000, key="mfs_cap")
        max_n = c4.number_input("Max schemes per CAP", 1, 10, 3, key="mfs_n")
        with st.expander("Advanced"):
            a1, a2, a3 = st.columns(3)
            hindsight = a1.radio(
                "CAP allocation", [True, False], key="mfs_hind",
                format_func=lambda h: "Signal Dashboard as-is" if h else "Signals only (no hindsight)",
                help="The Signal Dashboard uses 1-year FORWARD returns when 3 signals come together "
                     "(hindsight). 'Signals only' always uses the BUY/AVOID score.")
            sigma_mode = a2.radio(
                "Scheme σ", ["full", "known_then"], key="mfs_sig",
                format_func=lambda s: "Full history (as in your Excel)" if s == "full"
                else "Only data known on the date")
            refresh = a3.checkbox("Re-download scheme sheets now", key="mfs_refresh")
        submitted = st.form_submit_button("▶ Run", type="primary")

    # nothing heavy runs until Run is pressed, so the other tabs load instantly
    if submitted:
        st.session_state["mfs_ran"] = True
    if not st.session_state.get("mfs_ran"):
        st.info("Pick the dates and press **▶ Run**. The first run downloads every scheme's NAV + IR "
                "(about a minute); after that it is quick.")
        return
    if start >= end:
        st.error("Start date must be before the end date.")
        return
    token = int(pd.Timestamp.now().timestamp()) if refresh else 0
    try:
        res = _run(start, end, float(capital), int(max_n), hindsight, sigma_mode, token)
    except Exception as e:                                           # noqa: BLE001
        st.error(f"Could not run: {e}")
        return
    _, errs = _load_schemes(token)

    s, y, h = res["summary"], res["yearly"], res["holdings"]

    # ---------------- headline
    st.markdown(f"**{inr(s['Invested'])} invested on {s['Start date']:%d-%m-%Y} → "
                f"{inr(s['Final value'])} on {s['End date']:%d-%m-%Y}**")
    k = st.columns(6)
    k[0].metric("Final value", inr(s["Final value"]), inr(s["Profit"]) + " profit", border=True)
    k[1].metric("CAGR", pct(s["CAGR"]), f"{(s['CAGR'] - s['Nifty 50 CAGR']) * 100:+.2f}% vs Nifty 50",
                border=True)
    k[2].metric("Total return", pct(s["Total return"]), border=True)
    k[3].metric("Max drawdown", pct(s["Max drawdown"]), border=True)
    k[4].metric("Nifty 50 (same ₹)", inr(s["Nifty 50 final value"]), f"CAGR {pct(s['Nifty 50 CAGR'])}",
                delta_color="off", border=True)
    k[5].metric("Index mix (same weights)", inr(s["Index mix final value"]),
                f"CAGR {pct(s['Index mix CAGR'])}", delta_color="off", border=True)

    # ---------------- growth
    d = res["daily"].copy()
    iv = y[["To", "Index mix value"]].rename(columns={"To": "Date", "Index mix value": "Index mix (same weights)"})
    iv = pd.concat([pd.DataFrame({"Date": [y["From"].iloc[0]], "Index mix (same weights)": [s["Invested"]]}), iv])
    iv["Date"] = pd.to_datetime(iv["Date"])
    long = d.rename_axis("Date").reset_index().melt("Date", var_name="Series", value_name="Value")
    long = pd.concat([long, iv.melt("Date", var_name="Series", value_name="Value")])
    st.altair_chart(
        alt.Chart(long).mark_line().encode(
            x=alt.X("Date:T", title=None), y=alt.Y("Value:Q", title="₹", axis=alt.Axis(format=",.0f")),
            color=alt.Color("Series:N", legend=alt.Legend(orient="top", title=None)),
            tooltip=["Date:T", "Series:N", alt.Tooltip("Value:Q", format=",.0f")]).properties(height=380),
        width="stretch")

    # ---------------- year by year
    st.markdown("#### Year by year")
    bars = y.melt("Year", ["Return", "Index mix return", "Nifty 50 return"], var_name="Series", value_name="R")
    st.altair_chart(alt.Chart(bars.dropna()).mark_bar().encode(
        x="Year:O", xOffset="Series:N", y=alt.Y("R:Q", title="Return", axis=alt.Axis(format="%")),
        color=alt.Color("Series:N", legend=alt.Legend(orient="top", title=None)),
        tooltip=["Year", "Series", alt.Tooltip("R:Q", format=".2%")]).properties(height=260), width="stretch")

    table = pd.DataFrame({"Year": y["Year"], "From": y["From"], "To": y["To"]})
    for c in eng.CAPS:
        table[c] = [f"{r} · {w * 100:.0f}%" for r, w in zip(y[f"{c} rating"], y[f"{c} %"])]
    table["Start value"] = y["Start value"].map(inr)
    table["End value"] = y["End value"].map(inr)
    table["Return"] = y["Return"].map(pct)
    table["Index mix"] = y["Index mix return"].map(pct)
    table["Nifty 50"] = y["Nifty 50 return"].map(pct)
    table["Basis"] = y["Basis"]
    if not oldest_first:
        table = table.iloc[::-1]
    st.dataframe(table.style.map(lambda v: next((css for k_, css in RATING_CSS.items()
                                                 if isinstance(v, str) and v.startswith(k_)), ""),
                                 subset=eng.CAPS), width="stretch", hide_index=True)

    # ---------------- allocation chart
    st.markdown("#### Where the money was each year")
    st.altair_chart(alt.Chart(h).mark_bar().encode(
        x="Year:O", y=alt.Y("sum(Weight in portfolio):Q", title="Share", axis=alt.Axis(format="%")),
        color=alt.Color("Category:N", legend=alt.Legend(orient="top", title=None)),
        tooltip=["Year", "Category", "Scheme", alt.Tooltip("Amount invested:Q", format=",.0f"),
                 alt.Tooltip("Return:Q", format=".2%")]).properties(height=240), width="stretch")

    # ---------------- holdings of one year
    st.markdown("#### Schemes bought in a year")
    yr = st.selectbox("Year", y["Year"].tolist(), index=len(y) - 1, key="mfs_year")
    hy = h[h["Year"] == yr]
    st.dataframe(
        hy[["Category", "CAP rating", "CAP weight", "Scheme", "Picked by", "Zone priority", "σ bucket",
            "IR bucket", "IR", "Rank (z)", "Amount invested", "Buy NAV", "Sell NAV", "End value", "Return"]]
        .style.format({"CAP weight": "{:.0%}", "IR": "{:.1f}", "Zone priority": "{:.0f}",
                       "Amount invested": inr, "End value": inr, "Buy NAV": "{:.2f}", "Sell NAV": "{:.2f}",
                       "Return": "{:.2%}"}, na_rep="—"),
        width="stretch", hide_index=True)
    with st.expander(f"All schemes and their zones on the {yr} date"):
        u = res["universe"]
        u = u[pd.to_datetime(u["Rebalance date"]).dt.year == yr]
        st.dataframe(u.drop(columns=["Tab", "Rebalance date"]).style.format(
            {"IR": "{:.1f}", "Scheme mean": "{:.1f}", "Scheme σ": "{:.1f}", "z (σ from own mean)": "{:.2f}",
             "Zone priority": "{:.0f}", "NAV": "{:.2f}"}, na_rep="—"), width="stretch", hide_index=True)

    # ---------------- how it works
    with st.expander("How this works"):
        for step, txt in eng.HOW_IT_WORKS:
            st.markdown(f"**{step}** — {txt}")
        st.markdown("**Zones used**")
        st.dataframe(pd.DataFrame([(c, p, sb, ib) for c in eng.CAPS for sb, ib, p in eng.ZONES[c]],
                                  columns=["CAP", "Priority", "σ bucket", "IR bucket"]),
                     hide_index=True, width="stretch")
        bad = {c: e for c, e in errs.items() if e}
        if bad:
            st.caption("Scheme tabs that could not be downloaded: " +
                       "; ".join(f"{c}: {', '.join(e)}" for c, e in bad.items()))

    settings = {"Start date": str(start), "End date": str(end), "Invest (₹)": capital,
                "Max schemes per CAP": max_n,
                "CAP allocation": "Signal Dashboard as-is" if hindsight else "Signals only",
                "Scheme σ": "Full history" if sigma_mode == "full" else "Known on the date"}
    st.download_button("⬇️ Download Excel (all details)", eng.build_excel(res, settings),
                       file_name=f"MF_strategy_{start:%Y%m%d}_{end:%Y%m%d}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       type="primary", width="stretch", key="mfs_dl")


if __name__ == "__main__":
    st.set_page_config(page_title="MF Strategy", layout="wide")
    render()