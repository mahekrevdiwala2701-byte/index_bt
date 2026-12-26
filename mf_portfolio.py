"""Tab: MF Portfolio. The Signal Dashboard weights, invested in mutual fund schemes.

Rules
  1. The 6 ratio signals give the weights of Nifty / Midcap / Smallcap / Gold, exactly as on the
     Portfolio page (same code). Large Cap funds stand for Nifty.
  2. First signal: for every index with a weight, buy the scheme picked by mf_zone.py.
  3. Weight goes up (20 -> 30): the extra 10 buys a NEW scheme. Schemes already held are not touched.
  4. Weight goes down (40 -> 30): 10 is sold from the OLDEST scheme, then the next oldest.
  5. A scheme held for more than 1 year is sold, signal or not, and a new scheme is picked for that index.
Gold has no scheme data in this project, so gold is held as GOLDBEES and rule 5 does not apply to it.
"""
import io
import time
from datetime import date

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import mf_zone
from dashboard import INDICES, WEIGHT_SCHEMES, scheme_text
from portfolio import (FREQ, TRI_FILE, build_targets, drawdown, inr, load_prices, load_tri,
                       metrics, rebalance_bars, signal_data, tri_curve, yearly_returns)

CATEGORY = {"Nifty": "Large Cap", "Midcap": "Mid Cap", "Smallcap": "Small Cap"}
GOLD = "GOLDBEES"
HISTORY_START = mf_zone.FIRST_DAY.date()       # 01/01/2018: the history on this page is fixed from here to the last date
MAX_AGE = pd.DateOffset(years=1)
INDEX_TRI = {"Nifty": "nifty100_tri.csv", "Midcap": "midcap100_tri.csv", "Smallcap": "smallcap100_tri.csv"}
INDEX_ONLY = "Index only (same signals)"
COLOURS = {"MF portfolio": "#f43f5e", INDEX_ONLY: "#3b82f6", "Nifty 500 TRI": "#94a3b8"}


# ---------------------------------------------------------------- prices

class Prices:
    """Weekly value of anything that can be held. NAV = last one on or before the week's date."""

    def __init__(self, prices: pd.DataFrame):
        self.dates = pd.DatetimeIndex(prices["Date"])
        self.gold = prices["Gold"].to_numpy(float)
        self.navs = {c: mf_zone.nav_series(c, mf_zone.data_stamp()) for c in CATEGORY.values()}
        self.cache = {}

    def get(self, index: str, scheme: str) -> np.ndarray:
        key = (index, scheme)
        if key not in self.cache:
            if index == "Gold":
                self.cache[key] = self.gold
            else:
                if scheme == "INDEX TRI":
                    d = pd.read_csv(TRI_FILE.parent / INDEX_TRI[index], parse_dates=["Date"])
                    nav = d.set_index("Date")["TRI"].sort_index()
                else:
                    nav = self.navs[CATEGORY[index]][scheme]
                self.cache[key] = nav.reindex(self.dates, method="ffill").to_numpy(float)
        return self.cache[key]


# ---------------------------------------------------------------- engine

def zone_picker(basis: str, span: tuple = ()):
    """Returns pick(index, day, exclude) -> (scheme, reason)."""
    def pick(index, day, exclude):
        if index == "Gold":
            return GOLD, "Gold signal"
        t = mf_zone.rank_schemes(CATEGORY[index], day, basis, span)
        if t.empty:
            raise ValueError(f"no {CATEGORY[index]} scheme has an IR on {day:%d/%m/%Y}. "
                             "Pick a later start date.")
        free = t[~t["Scheme"].isin(exclude)]
        r = (free if len(free) else t).iloc[0]
        aum = "not known" if pd.isna(r["AUM (₹ crore)"]) else f"₹{r['AUM (₹ crore)']:,.0f} cr"
        return r["Scheme"], (f"σ {r['Sigma zone']}, IR {r['IR zone']}: score {r['Zone score']:.2f}, "
                             f"σ row total {r['σ row total']:.2f}, AUM {aum}")
    return pick


def index_picker(index, day, exclude):
    """Buys the index itself instead of a fund."""
    return (GOLD if index == "Gold" else "INDEX TRI"), ""


def run(px: Prices, targets: dict, pick, cost: float, initial: float, yearly_switch: bool = True) -> tuple:
    """(weekly value, trades, lots held at the end). targets = {bar: {index: weight 0-1}}."""
    first, lots, trades, equity = min(targets), [], [], []
    weight = dict.fromkeys(INDICES, 0.0)

    def value(lot, i):
        return lot["units"] * px.get(lot["Index"], lot["Scheme"])[i]

    def log(i, action, lot, amount, why):
        trades.append({"Date": px.dates[i], "Action": action, "Index": lot["Index"], "Scheme": lot["Scheme"],
                       "Amount": amount, "Bought on": lot["Bought on"], "Reason": why, "_bar": i})

    def buy(i, index, money, why, also_skip=()):
        held = {x["Scheme"] for x in lots if x["Index"] == index}
        scheme, reason = pick(index, px.dates[i], held | set(also_skip))
        price = px.get(index, scheme)[i]
        if not price > 0:
            raise ValueError(f"{scheme} has no price on {px.dates[i]:%d/%m/%Y}")
        lot = {"Index": index, "Scheme": scheme, "Bought on": px.dates[i],
               "units": money * (1 - cost) / price, "Buy price": price, "Why picked": reason}
        lots.append(lot)
        log(i, "BUY", lot, money, "; ".join(x for x in (why, reason) if x))

    def sell(i, lot, share, why):
        """Sell a share of one lot; returns the money after cost."""
        amount = value(lot, i) * share
        log(i, "SELL" if share >= 1 else "SELL PART", lot, amount, why)
        lot["units"] *= 1 - share
        if share >= 1:
            lots.remove(lot)
        return amount * (1 - cost)

    for i in range(first, len(px.dates)):
        if i in targets:
            new = targets[i]
            start = not lots
            cash = float(initial) if start else 0.0
            for n in INDICES:                                   # weights that went down: oldest first
                if new[n] < weight[n] - 1e-9:
                    mine = sorted((x for x in lots if x["Index"] == n), key=lambda x: x["Bought on"])
                    text = f"{n} {weight[n]:.0%} → {new[n]:.0%}"
                    if new[n] <= 1e-9:
                        cash += sum(sell(i, x, 1.0, text) for x in mine)
                        continue
                    need = sum(value(x, i) for x in mine) * (1 - new[n] / weight[n])
                    for lot in mine:
                        v = value(lot, i)
                        share = min(1.0, need / v)
                        cash += sell(i, lot, 1.0 if share > 1 - 1e-9 else share, f"{text}, oldest scheme first")
                        need -= v * share
                        if need <= 1e-6:
                            break
            up = {n: new[n] - weight[n] for n in INDICES if new[n] > weight[n] + 1e-9}
            for n, extra in up.items():                         # weights that went up: new scheme
                buy(i, n, cash * extra / sum(up.values()),
                    f"First signal: {n} {new[n]:.0%}" if start else f"{n} {weight[n]:.0%} → {new[n]:.0%}")
            weight = dict(new)
        old = [x for x in lots if yearly_switch and x["Index"] != "Gold"
               and px.dates[i] > x["Bought on"] + MAX_AGE]
        for lot in old:
            money = sell(i, lot, 1.0, "Held more than 1 year")
            buy(i, lot["Index"], money, "Replaces a scheme held more than 1 year", [lot["Scheme"]])
        equity.append(sum(value(x, i) for x in lots))

    eq = pd.Series(equity, index=px.dates[first:])
    held = pd.DataFrame([{"Index": x["Index"], "Scheme": x["Scheme"], "Bought on": x["Bought on"],
                          "Must be replaced after": pd.NaT if x["Index"] == "Gold" else x["Bought on"] + MAX_AGE,
                          "Value": value(x, len(px.dates) - 1),
                          "Return %": (px.get(x["Index"], x["Scheme"])[-1] / x["Buy price"] - 1) * 100,
                          "Why picked": x["Why picked"]} for x in lots])
    held.insert(4, "Weight %", held["Value"] / held["Value"].sum() * 100)
    held["_order"] = held["Index"].map(INDICES.index)
    held = held.sort_values(["_order", "Bought on"]).drop(columns="_order").reset_index(drop=True)
    return eq, pd.DataFrame(trades), held


def to_excel(held, trades, today: dict, yearly, stats) -> bytes:
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="xlsxwriter", datetime_format="dd-mmm-yyyy") as xw:
        sheets = {"Holdings now": held, "All trades": trades.drop(columns="_bar"),
                  "Results": stats.rename_axis("Portfolio").reset_index(), "Yearly returns %": yearly.reset_index()}
        sheets.update({f"{c} ranking": t for c, t in today.items()})
        fmt = xw.book.add_format({"num_format": "#,##0.00"})
        for name, t in sheets.items():
            t.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            ws.freeze_panes(1, 0)
            for k, c in enumerate(t.columns):
                wide = {"Scheme": 44, "Reason": 95, "Why picked": 80, "Portfolio": 26}.get(c, max(13, len(str(c)) + 2))
                ws.set_column(k, k, wide, fmt if pd.api.types.is_float_dtype(t[c]) else None)
    return bio.getvalue()


# ---------------------------------------------------------------- page

def line_chart(curves: dict, title: str, fmt: str) -> None:
    long = pd.concat([s.rename("Value").rename_axis("Date").reset_index().assign(Line=n)
                      for n, s in curves.items()])
    st.altair_chart(alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("Date:T", title=None), y=alt.Y("Value:Q", title=title, scale=alt.Scale(zero=False)),
        color=alt.Color("Line:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=list(curves), range=[COLOURS[n] for n in curves])),
        tooltip=[alt.Tooltip("Date:T", format="%d/%m/%Y"), "Line:N", alt.Tooltip("Value:Q", format=fmt)],
    ).properties(height=340).interactive(), use_container_width=True)


@st.cache_data(ttl=3600, show_spinner="Loading index prices and signals...")
def index_inputs() -> tuple:
    """(weekly prices, signals, load number). Kept for an hour, so changing a date does not download the
    Google Sheets again. The load number tells targets_for when newer data came in."""
    return load_prices(), signal_data(), time.time_ns()


@st.cache_data(show_spinner=False, max_entries=100)
def targets_for(start, end, lag: int, rank_w: tuple, load_no: int, _prices, _data) -> tuple:
    """Signal weights between two dates. _prices = weekly prices up to the end date."""
    prices, data = _prices, _data
    bars = rebalance_bars(prices["Date"], pd.Timestamp(start), FREQ[next(iter(FREQ))])
    return build_targets(data, prices, bars, lag, only_on_change=True, rank_w=rank_w)


@st.fragment                                    # a click here does not rerun the other tabs
def render(oldest_first: bool = True) -> None:
    st.title("MF Portfolio")
    st.caption("Same signals and weights as the Portfolio page, invested in the scheme picked from the zone "
               f"pivots. Default weights: {scheme_text()}.")
    try:
        prices, data, load_no = index_inputs()
    except Exception as e:                                       # noqa: BLE001
        st.error(f"Could not load the index data: {e}")
        return
    last = prices["Date"].iloc[-1].date()

    c1, c2, c3, c4, c5 = st.columns(5)
    start = c1.date_input("Start date", date(2018, 4, 1), min_value=HISTORY_START, max_value=last,
                          format="DD/MM/YYYY", key="mfp_start")
    end = c2.date_input("End date", last, min_value=HISTORY_START, max_value=last,
                        format="DD/MM/YYYY", key="mfp_end")
    amount = c3.number_input("Amount invested (₹)", min_value=1000, value=100000, step=10000, key="mfp_amount")
    rank_w = WEIGHT_SCHEMES[c4.selectbox("Weights", list(WEIGHT_SCHEMES), key="mfp_scheme")]
    cost = c5.number_input("Cost per trade (%)", 0.0, 5.0, 0.0, 0.05, key="mfp_cost",
                           help="Charged on every rupee bought or sold. Put exit load here if you want it counted.") / 100
    lag = int(st.checkbox("Trade one week after the signal", value=True, key="mfp_lag"))
    basis = st.radio("Zone scores from", [mf_zone.WHOLE, mf_zone.KNOWN], horizontal=True, key="mfp_basis",
                     help="Selected dates builds one set of zones from every day between the Start date and the "
                          "End date, so it also uses results from after each buy. The second option uses only "
                          "results already known on each buy date.")
    if end <= start:
        st.warning("End date must be after the start date.")
        return
    span = (start, end)
    mf_zone.excel_button(start, min(end, mf_zone.last_ir_day()), "mfp_zones")
    if basis == mf_zone.WHOLE:
        empty = [c for c in CATEGORY.values() if mf_zone.pivot1(c, False, mf_zone.data_stamp(), span).empty]
        if empty:
            st.warning(f"No zones for {', '.join(empty)}: no day between these dates has a 1-year result yet. "
                       f"Pick an earlier start date, or choose '{mf_zone.KNOWN}'.")
            return

    prices = prices[prices["Date"] <= pd.Timestamp(end)].reset_index(drop=True)
    targets, table = targets_for(start, end, lag, rank_w, load_no, prices, data)
    if not targets or len(prices) - min(targets) < 8:
        st.warning("Not enough weeks with all 6 signals between these dates.")
        return
    try:
        with st.spinner("Picking schemes..."):
            px = Prices(prices)
            eq, trades, held = run(px, targets, zone_picker(basis, span), cost, amount)
            index_eq = run(px, targets, index_picker, cost, amount, yearly_switch=False)[0]
    except Exception as e:                                       # noqa: BLE001
        st.error(f"Could not run the portfolio: {e}")
        return
    curves = {"MF portfolio": eq, INDEX_ONLY: index_eq}
    tri500, _ = load_tri()
    if tri500 is not None:
        bench = tri_curve(prices, tri500, min(targets), cost, amount)
        if bench is not None:
            curves["Nifty 500 TRI"] = bench
    stats = pd.DataFrame({n: metrics(s, amount, 0.06) for n, s in curves.items()}).T

    today = prices["Date"].iloc[-1]
    newest = trades[trades["_bar"] == trades["_bar"].max()]
    st.subheader(f"Hold on {today:%d/%m/%Y}")
    num, day = st.column_config.NumberColumn, st.column_config.DateColumn
    st.dataframe(held, hide_index=True, use_container_width=True, column_config={
        "Bought on": day(format="DD/MM/YYYY"), "Must be replaced after": day(format="DD/MM/YYYY"),
        "Weight %": num(format="%.1f%%"), "Value": num("Value (₹)", format="%.0f"), "Return %": num(format="%.1f%%")})
    target = table.iloc[-1]
    st.caption("Signal weights now: " + ", ".join(f"{n} {target[f'{n} %']:g}%" for n in INDICES)
               + f". Last trade: {newest['Date'].iloc[0]:%d/%m/%Y}. Actual weights drift from the signal weights "
                 "because schemes already held are never topped up or trimmed to rebalance.")

    st.subheader("Which scheme would be picked today")
    ranking = {}
    for tab, (n, cat) in zip(st.tabs(list(CATEGORY.values())), CATEGORY.items()):
        t = mf_zone.rank_schemes(cat, today, basis, span)
        t.insert(1, "Held", t["Scheme"].isin(held.loc[held["Index"] == n, "Scheme"]).map({True: "Yes", False: ""}))
        ranking[cat] = t
        tab.dataframe(t, hide_index=True, use_container_width=True, column_config={
            c: num(format="%.2f") for c in ("IR", "Sigma", "Zone score", "σ row total", "IR column total")}
            | {"AUM (₹ crore)": num(format="%.0f")})
    st.caption("Highest zone score first, then σ row Grand Total, IR column Grand Total and AUM. "
               "A scheme you already hold is skipped, so the next one is bought.")

    st.subheader("Growth of your money")
    line_chart(curves, "Value (₹)", ",.0f")
    show = stats.drop(columns=["Final value", "Years"]).copy()
    show.insert(0, "Final value", [inr(v) for v in stats["Final value"]])
    st.dataframe(show, use_container_width=True, column_config={
        **{c: num(format="%.1f%%") for c in show.columns if c.endswith("%")},
        "Sharpe": num(format="%.2f"), "Calmar": num(format="%.2f")})
    st.caption(f"**{INDEX_ONLY}** follows the same signals, weights and dates, but buys the Nifty 100, Midcap 100 and "
               "Smallcap 100 indices (dividends included) and GOLDBEES instead of funds. "
               "**Nifty 500 TRI** is bought once and held.")
    st.subheader("Drawdown")
    line_chart({n: drawdown(s, amount) for n, s in curves.items()}, "Drawdown %", ".1f")
    st.subheader("Calendar-year returns")
    yearly = yearly_returns(curves, amount)
    st.dataframe(yearly.sort_index(ascending=oldest_first), use_container_width=True,
                 column_config={c: num(format="%.1f%%") for c in yearly.columns})

    st.subheader(f"Every trade ({len(trades)})")
    log = trades.drop(columns="_bar")
    st.dataframe(log if oldest_first else log.iloc[::-1], hide_index=True, use_container_width=True, height=420,
                 column_config={"Date": day(format="DD/MM/YYYY"), "Bought on": day(format="DD/MM/YYYY"),
                                "Amount": num("Amount (₹)", format="%.0f")})
    st.download_button("⬇️ Download everything (Excel)", to_excel(held, trades, ranking, yearly, stats),
                       "mf_portfolio.xlsx", key="mfp_dl")

    with st.expander("Assumptions and limits (read before trusting the numbers)"):
        aum_day = mf_zone.load_aum()["AUM date"].dropna().max()
        st.markdown(
            f"- **'{mf_zone.WHOLE}' looks ahead.** Zone scores then include results from after each buy date. "
            f"Use '{mf_zone.KNOWN}' to judge the method.\n"
            "- **The ratio signals look ahead too**: their regression lines are fitted on all weeks.\n"
            f"- **AUM is the {aum_day} figure for every date.** Older AUM is not in this project.\n"
            "- **Only funds that exist today are in the data.** Closed or merged funds are missing.\n"
            "- **Exit load and capital gains tax are not counted**, and this method sells often.\n"
            "- **Gold is GOLDBEES**, because the project has no gold fund data.\n"
            "- **Not advice.** This replays past data.")


if __name__ == "__main__":
    st.set_page_config(page_title="MF Portfolio", layout="wide")
    render()