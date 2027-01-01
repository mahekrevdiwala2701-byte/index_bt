"""Tab: MF Portfolio. The Signal Dashboard weights, invested in mutual fund schemes.

Rules
  1. The 6 ratio signals give the weights of Nifty / Midcap / Smallcap / Gold, exactly as on the
     Portfolio page (same code). Large Cap funds stand for Nifty.
  2. The weight of an index is split into parts, and every part is a different scheme (SPLIT):
        50% -> 20 + 20 + 10 (3 schemes)     30% -> 20 + 10 (2 schemes)     20% -> 20 (1 scheme)
     The best scheme picked by mf_zone.py gets the first part, the second best the next part, and so on.
  3. Weight goes up: only the missing parts are bought, each in a NEW scheme. 30 -> 50 buys one 20% part,
     20 -> 50 buys a 20% and a 10% part, 20 -> 30 buys a 10% part. Schemes already held are not touched.
  4. Weight goes down: whole parts are sold, so the parts left are those of the new weight. If two schemes
     have the size that must go, the OLDEST goes first (FIFO); bought on the same day: the lower return goes.
     50 -> 30 is different (LOW_RETURN_FIRST): of the two 20% schemes, the one with the lower return goes.
  5. A scheme held for more than 1 year (MAX_YEARS) is swapped for a new scheme, signal or not. Only that part
     moves: same size, the money left after tax, nothing else is rebalanced. The new scheme must pass rule 6.
     If none does, the old scheme is NOT sold: it is held and checked again every month (CHECK_MONTHS) until a
     new scheme passes, or until a signal sells it.
  6. A scheme is bought only if its zone edge was above 1 in the month of the buy or the 2 months before.
     If too few schemes have that, an edge above 0.8 in 4 months is enough. A lower edge is never bought.
     One scheme never fills two parts. The index is never bought. When a signal buys a part and no scheme passes,
     the money of that part waits as cash (no return) and is checked every month (CHECK_MONTHS) until one passes.
     When a weight goes down, waiting cash is used before any scheme is sold.
  7. Tax (tax.py) is paid on every sale. Every value is after the tax that is due if all is sold that day.
Gold has no scheme data in this project, so gold is one GOLDBEES holding: rules 2 and 5 do not apply to it.
"""
import io
import time
from datetime import date

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import mf_zone
import tax
from dashboard import INDICES, WEIGHT_SCHEMES, scheme_text
from portfolio import (FREQ, TRI_FILE, build_targets, drawdown, inr, load_prices, load_tri,
                       metrics, rebalance_bars, signal_data, tri_curve, yearly_returns)

CATEGORY = {"Nifty": "Large Cap", "Midcap": "Mid Cap", "Smallcap": "Small Cap"}
GOLD = "GOLDBEES"
HISTORY_START = date(2010, 1, 1)               # default Start date, and the earliest one that can be picked
MAX_YEARS = 1                                  # a scheme held longer than this is swapped for a new scheme
CHECK_MONTHS = 1                               # no scheme passes: hold the old one (or cash) and look again after this many months
CASH = "Cash (no scheme passed yet)"           # money of a part that waits for a scheme
CASH_IN, CASH_OUT = "KEEP CASH", "USE CASH"    # trades of waiting cash; all others start with BUY or SELL
# weight of an index -> size of each scheme in it, best scheme first. A weight that is not listed is cut
# into 20s and the rest: 40 -> 20 + 20, 10 -> 10, 35 -> 20 + 15, 65 -> 20 + 20 + 20 + 5.
SPLIT = {50: (20, 20, 10), 30: (20, 10), 20: (20,)}
# (old weight, new weight) where the scheme with the lower return is sold instead of the oldest one.
# Add (50, 20) here to use the same rule when 50 goes to 20.
LOW_RETURN_FIRST = {(50, 30)}
INDEX_TRI = {"Nifty": "nifty100_tri.csv", "Midcap": "midcap100_tri.csv", "Smallcap": "smallcap100_tri.csv"}
# held only by the "Index only" line
INDEX_FUND = {"Nifty": "Nifty 100 index", "Midcap": "Midcap 100 index", "Smallcap": "Smallcap 100 index"}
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
            elif scheme == CASH:
                self.cache[key] = np.ones(len(self.dates))
            else:
                if scheme == INDEX_FUND[index]:
                    d = pd.read_csv(TRI_FILE.parent / INDEX_TRI[index], parse_dates=["Date"])
                    nav = d.set_index("Date")["TRI"].sort_index()
                else:
                    nav = self.navs[CATEGORY[index]][scheme]
                self.cache[key] = nav.reindex(self.dates, method="ffill").to_numpy(float)
        return self.cache[key]


# ---------------------------------------------------------------- engine

def zone_picker(basis: str, span: tuple = ()):
    """Returns pick(index, day, held) -> (scheme, reason). held = schemes that cannot be picked.
    The scheme is None if no new one passes the edge limits: never the index, never a lower edge."""
    def pick(index, day, held):
        if index == "Gold":
            return GOLD, "Gold signal"
        t = mf_zone.rank_schemes(CATEGORY[index], day, basis, span)
        t = t[~t["Scheme"].isin(held)]                          # one scheme never fills two parts
        ok = t[t["Can be picked"] != mf_zone.PICK_LABELS[2]]
        limits = (f"above {mf_zone.MIN_EDGE:g} in {mf_zone.LOOKBACK} months or above {mf_zone.MIN_EDGE_MORE:g} "
                  f"in {mf_zone.LOOKBACK_MORE} months")
        if ok.empty:
            return None, f"No other {CATEGORY[index]} scheme has an edge {limits}"
        r = ok.iloc[0]
        low = ("" if r["Can be picked"] == mf_zone.PICK_LABELS[0] else
               f"no other scheme above {mf_zone.MIN_EDGE:g} in {mf_zone.LOOKBACK} months, so above "
               f"{mf_zone.MIN_EDGE_MORE:g} in {mf_zone.LOOKBACK_MORE} months; ")
        aum = "not known" if pd.isna(r["AUM (₹ crore)"]) else f"₹{r['AUM (₹ crore)']:,.0f} cr"
        return r["Scheme"], (f"{low}rank {r['Pick order']}, zone of {r['Best month']}: σ {r['Sigma zone']}, IR {r['IR zone']}, "
                             f"edge {r['Zone score']:.2f}, σ row total {r['σ row total']:.0%}, AUM {aum}")
    return pick


def index_picker(index, day, held):
    """Buys the index itself instead of a fund."""
    return (GOLD if index == "Gold" else INDEX_FUND[index]), ""


def parts_of(weight: float) -> list:
    """0.5 -> [20, 20, 10]: the size of every scheme for one index weight, in % of the portfolio."""
    w = round(weight * 100)
    return list(SPLIT.get(w) or [20] * (w // 20) + [w % 20] * (w % 20 > 0))


def money_in(actions: pd.Series) -> pd.Series:
    """True for a trade that puts money into a holding, False for one that takes it out."""
    return actions.str.startswith("BUY") | actions.eq(CASH_IN)


def replay(trades: pd.DataFrame, price: pd.Series, bar_price: np.ndarray, cost: float) -> pd.DataFrame:
    """Units, and the tax due if all is sold, of one holding on every day of price. trades = all trades of this
    holding, bar_price = Prices.get() of it."""
    cost = 0.0 if trades["Scheme"].iloc[0] == CASH else cost
    lots, states = tax.Lots(), {}
    for day, bar, amount, is_in in zip(trades["Date"], trades["_bar"], trades["Amount"], money_in(trades["Action"])):
        p = bar_price[bar]
        if is_in:
            lots.buy(day, amount * (1 - cost) / p, amount)
        else:
            lots.sell(day, amount / p, p * (1 - cost))
        states[day] = [tuple(b) for b in lots.buys]
    units, due = np.zeros(len(price)), np.zeros(len(price))
    p, days = price.to_numpy(float), price.index
    starts = [days.searchsorted(d) for d in states] + [len(days)]
    for buys, a, b in zip(states.values(), starts, starts[1:]):
        for bought, n, unit_cost in buys:
            units[a:b] += n
            due[a:b] += n * np.maximum(p[a:b] - unit_cost, 0) * tax.rate(bought, days[a:b])
    return pd.DataFrame({"Units": units, "Tax if sold": due}, index=days)


def daily_value(px: "Prices", trades: pd.DataFrame, eq: pd.Series, tri: dict, gold: pd.Series, cost: float) -> pd.DataFrame:
    """run() values the portfolio once a week. Same holdings, valued on every trading day. tri = {index: daily TRI}.
    Columns: "Before tax" = market value (tax of past sales is paid), "After tax" = if all is sold that day."""
    days = tri["Nifty"].loc[eq.index[0]:eq.index[-1]].index.union(eq.index)
    out = pd.DataFrame(0.0, index=days, columns=["Before tax", "After tax"])
    for (index, scheme), t in trades.groupby(["Index", "Scheme"]):
        s = daily_price(px, index, scheme, tri, gold).reindex(days, method="ffill").fillna(0.0)
        r = replay(t, s, px.get(index, scheme), cost)
        out["Before tax"] += r["Units"] * s
        out["After tax"] += r["Units"] * s - r["Tax if sold"]
    if (out["After tax"].reindex(eq.index) / eq - 1).abs().max() > 1e-6:
        raise ValueError("daily and weekly portfolio values do not agree")
    return out


def daily_price(px: "Prices", index: str, scheme: str, tri: dict, gold: pd.Series) -> pd.Series:
    if index == "Gold":
        return gold
    if scheme == CASH:
        return pd.Series(1.0, index=px.dates)
    return tri[index] if scheme == INDEX_FUND[index] else px.navs[CATEGORY[index]][scheme].dropna()


def run(px: Prices, targets: dict, pick, cost: float, initial: float, split: bool = True) -> tuple:
    """(weekly value after tax, trades, lots held at the end). targets = {bar: {index: weight 0-1}}.
    split=False holds every index as one piece: no parts from SPLIT and no swapping after MAX_YEARS."""
    first, lots, trades, equity = min(targets), [], [], []
    weight = dict.fromkeys(INDICES, 0.0)

    def value(lot, i):
        return lot["units"] * px.get(lot["Index"], lot["Scheme"])[i]

    def tax_due(lot, i):
        return lot["Tax lots"].due(px.dates[i], px.get(lot["Index"], lot["Scheme"])[i])

    def gain(lot, i):
        """Return since the lot was bought."""
        return px.get(lot["Index"], lot["Scheme"])[i] / lot["Buy price"] - 1

    def log(i, action, lot, part, amount, why, sale=(np.nan, np.nan, "")):
        trades.append({"Date": px.dates[i], "Action": action, "Index": lot["Index"], "Scheme": lot["Scheme"],
                       "Part %": part, "Amount": amount, "Bought on": lot["Bought on"],
                       "Return %": np.nan if action in ("BUY", CASH_IN, CASH_OUT) else gain(lot, i) * 100,
                       "Gain": sale[0], "Held for": sale[2], "Tax": sale[1], "Reason": why, "_bar": i})

    def next_check(lot):
        """After this date the lot is due for a swap: MAX_YEARS after the buy, then CHECK_MONTHS later each time
        no new scheme passed. Waiting cash: every CHECK_MONTHS."""
        if lot["Scheme"] == CASH:
            return lot["Bought on"] + pd.DateOffset(months=CHECK_MONTHS * (1 + lot["Failed checks"]))
        return lot["Bought on"] + pd.DateOffset(years=MAX_YEARS, months=CHECK_MONTHS * lot["Failed checks"])

    def buy(i, index, part, money, why, found=None):
        """found = (scheme, reason) if it is already picked."""
        held = {x["Scheme"] for x in lots if x["Index"] == index}
        scheme, reason = found or pick(index, px.dates[i], held)
        waits = scheme is None
        if waits:
            scheme, reason = CASH, f"{reason}, so the money waits as cash and is checked every month"
        price = px.get(index, scheme)[i]
        if not price > 0:
            raise ValueError(f"{scheme} has no price on {px.dates[i]:%d/%m/%Y}")
        lot = {"Index": index, "Scheme": scheme, "Part": part, "Bought on": px.dates[i],
               "units": money * (1 - cost * (not waits)) / price, "Buy price": price, "Why picked": reason,
               "Failed checks": 0, "Tax lots": tax.Lots()}
        lot["Tax lots"].buy(px.dates[i], lot["units"], money)
        lots.append(lot)
        log(i, CASH_IN if waits else "BUY", lot, part, money, "; ".join(x for x in (why, reason) if x))

    def buy_more(i, lot, part, money, why):
        """Make a holding bigger; its buy price becomes the average."""
        price = px.get(lot["Index"], lot["Scheme"])[i]
        waits = lot["Scheme"] == CASH
        log(i, CASH_IN if waits else "BUY MORE", lot, part, money, why)
        units = money * (1 - cost * (not waits)) / price
        lot["Tax lots"].buy(px.dates[i], units, money)
        lot["Buy price"] = (lot["units"] * lot["Buy price"] + units * price) / (lot["units"] + units)
        lot["units"] += units
        lot["Part"] += part

    def sell(i, lot, part, why):
        """Sell some or all of the part of one lot; returns the money after cost and tax."""
        whole = part >= lot["Part"]
        share = 1.0 if whole else part / lot["Part"]
        amount, is_cash = value(lot, i) * share, lot["Scheme"] == CASH
        fee = 0.0 if is_cash else cost
        sale = lot["Tax lots"].sell(px.dates[i], lot["units"] * share, px.get(lot["Index"], lot["Scheme"])[i] * (1 - fee))
        log(i, CASH_OUT if is_cash else "SELL" if whole else "SELL PART", lot, part, amount, why,
            (np.nan, np.nan, "") if is_cash else sale)
        if whole:
            lots[:] = [x for x in lots if x is not lot]
        else:
            lot["units"] *= 1 - part / lot["Part"]
            lot["Part"] -= part
        return amount * (1 - fee) - sale[1]

    def change(i, index, old, new):
        """Sell what no longer fits the new weight. Returns (money, [(lot or None, part to buy)])."""
        need = parts_of(new) if split and index != "Gold" else [round(new * 100)] if new > 1e-9 else []
        by_return = (round(old * 100), round(new * 100)) in LOW_RETURN_FIRST
        # first in this list = first to be sold; waiting cash goes before any scheme
        queue = sorted((x for x in lots if x["Index"] == index),
                       key=lambda x: (x["Scheme"] != CASH, *((gain(x, i),) if by_return else (x["Bought on"], gain(x, i)))))
        stay = []
        for lot in reversed(queue):                             # the last to be sold keeps its place first
            if lot["Part"] in need:
                need.remove(lot["Part"])
                stay.append(lot)
        go = [x for x in queue if not any(x is y for y in stay)]
        rule = "lowest return first" if by_return else "oldest first"
        cash, orders = 0.0, []
        for part in list(need):                                 # no lot of this size: resize one (e.g. 40 -> 30)
            lot = next((x for x in reversed(go) if x["Part"] > part), None) or next(iter(reversed(go)), None)
            if lot is None:
                break
            need.remove(part)
            go = [x for x in go if x is not lot]
            if lot["Part"] > part:
                cash += sell(i, lot, lot["Part"] - part, f"{index} {old:.0%} → {new:.0%}, cut to {part}%")
            else:
                orders.append((lot, part - lot["Part"]))
        for lot in go:
            why = f"{index} {old:.0%} → {new:.0%}"
            rivals = [x for x in stay if x["Part"] == lot["Part"] and CASH not in (x["Scheme"], lot["Scheme"])]
            if rivals:                                          # there was a choice: show both sides of it
                why += f", {rule}: {lot['Part']}% part, bought {lot['Bought on']:%d/%m/%Y}, return {gain(lot, i):.1%}; kept " + \
                    ", ".join(f"{x['Scheme']} (bought {x['Bought on']:%d/%m/%Y}, {gain(x, i):.1%})" for x in rivals)
            cash += sell(i, lot, lot["Part"], why)
        return cash, orders + [(None, p) for p in need]

    for i in range(first, len(px.dates)):
        if i in targets:
            new = targets[i]
            start = not lots
            cash, orders = float(initial) if start else 0.0, []
            for n in INDICES:                                   # sell first, in every index
                if abs(new[n] - weight[n]) > 1e-9:
                    money, todo = change(i, n, weight[n], new[n])
                    cash += money
                    orders += [(n, lot, part) for lot, part in todo]
            points = sum(part for *_, part in orders)
            for n, lot, part in orders:                         # then buy; biggest part = best scheme
                text = f"First signal: {n} {new[n]:.0%}" if start else f"{n} {weight[n]:.0%} → {new[n]:.0%}"
                if lot is None:
                    buy(i, n, part, cash * part / points, text)
                else:
                    buy_more(i, lot, part, cash * part / points, text)
            weight = dict(new)
        for n in INDICES if split else ():
            old = [x for x in lots if x["Index"] == n and n != "Gold" and px.dates[i] > next_check(x)]
            old.sort(key=lambda x: -x["Part"])                  # the best new scheme gets the biggest part
            taken = {x["Scheme"] for x in lots if x["Index"] == n}      # also those swapped out today
            for x in old:
                found = pick(n, px.dates[i], taken)             # look first, sell only if there is a new scheme
                if found[0] is None:
                    x["Failed checks"] += 1                     # hold it (or the cash), look again next month
                    continue
                taken.add(found[0])
                late = f" (no new scheme passed in {x['Failed checks']} earlier monthly checks)" if x["Failed checks"] else ""
                if x["Scheme"] == CASH:
                    money = sell(i, x, x["Part"], f"A scheme passed after {x['Failed checks'] + 1} monthly checks: {found[0]}")
                    buy(i, n, x["Part"], money, "Bought with the cash that waited for a scheme", found)
                    continue
                money = sell(i, x, x["Part"], f"Held more than {MAX_YEARS} year, swapped for {found[0]}{late}")
                buy(i, n, x["Part"], money, f"Replaces {x['Scheme']}, held more than {MAX_YEARS} year", found)
        equity.append(sum(value(x, i) - tax_due(x, i) for x in lots))

    eq = pd.Series(equity, index=px.dates[first:])
    held = pd.DataFrame([{"Index": x["Index"], "Scheme": x["Scheme"], "Part %": x["Part"], "Bought on": x["Bought on"],
                          "Replace after": pd.NaT if x["Index"] == "Gold" else next_check(x),
                          "Value": value(x, len(px.dates) - 1), "Tax if sold": tax_due(x, len(px.dates) - 1),
                          "Return %": (px.get(x["Index"], x["Scheme"])[-1] / x["Buy price"] - 1) * 100,
                          "Why picked": x["Why picked"]} for x in lots])
    held.insert(5, "Weight %", held["Value"] / held["Value"].sum() * 100)
    held["_order"] = held["Index"].map(INDICES.index)
    held = held.sort_values(["_order", "Part %", "Bought on"], ascending=[True, False, True]).drop(columns="_order").reset_index(drop=True)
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
    start = c1.date_input("Start date", HISTORY_START, min_value=HISTORY_START, max_value=last,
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
            index_eq = run(px, targets, index_picker, cost, amount, split=False)[0]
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
        "Bought on": day(format="DD/MM/YYYY"), "Replace after": day(format="DD/MM/YYYY"),
        "Weight %": num(format="%.1f%%"), "Value": num("Value (₹)", format="%.0f"),
        "Tax if sold": num("Tax if sold now (₹)", format="%.0f"), "Return %": num(format="%.1f%%")})
    target = table.iloc[-1]
    st.caption("Signal weights now: " + ", ".join(f"{n} {target[f'{n} %']:g}%" for n in INDICES)
               + f". Last trade: {newest['Date'].iloc[0]:%d/%m/%Y}. Actual weights drift from the signal weights "
                 "because schemes already held are not rebalanced. Part % is the size a scheme was bought for: "
                 + "; ".join(f"{w}% = {' + '.join(map(str, p))}" for w, p in SPLIT.items())
               + f". Replace after = {MAX_YEARS} year after the buy; if no scheme passed then, the next monthly check. "
                 f"{CASH} = money of a part for which no scheme passes the edge limit; it is checked every month.")

    st.subheader("Which scheme would be picked today")
    ranking = {}
    for tab, (n, cat) in zip(st.tabs(list(CATEGORY.values())), CATEGORY.items()):
        t = mf_zone.rank_schemes(cat, today, basis, span)
        t.insert(1, "Held", t["Scheme"].isin(held.loc[held["Index"] == n, "Scheme"]).map({True: "Yes", False: ""}))
        ranking[cat] = t
        tab.dataframe(t, hide_index=True, use_container_width=True, column_config={
            c: num(format="%.2f") for c in ("IR", "Sigma", "Zone score", "σ row total", "IR column total",
                                            *mf_zone.EDGE_COLUMNS)}
            | {"AUM (₹ crore)": num(format="%.0f")})
        with tab.expander(f"{cat}: edge of every zone used for this pick"):
            known = basis == mf_zone.KNOWN
            st.dataframe(mf_zone.styled_scores(mf_zone.zone_scores(
                cat, today if known else None, basis, span, mf_zone.data_stamp())), use_container_width=True)
    st.caption(f"Zone score = the best edge of this month and the {mf_zone.LOOKBACK - 1} months before it "
               f"(a {mf_zone.LOOKBACK_MORE}th month is added for a scheme with no edge above {mf_zone.MIN_EDGE:g} in them). Highest first, "
               "then σ row Grand Total, IR column Grand Total and AUM. An edge above "
               f"{mf_zone.MIN_EDGE:g} in {mf_zone.LOOKBACK} months comes first, then above {mf_zone.MIN_EDGE_MORE:g} in {mf_zone.LOOKBACK_MORE} months. Others are never picked. A scheme you already hold is skipped. For a weight of 50% the first three "
               "are bought (20 / 20 / 10), for 30% the first two (20 / 10), for 20% only the first.")

    st.subheader("Growth of your money")
    line_chart(curves, "Value (₹)", ",.0f")
    show = stats.drop(columns=["Final value", "Years"]).copy()
    show.insert(0, "Final value", [inr(v) for v in stats["Final value"]])
    st.dataframe(show, use_container_width=True, column_config={
        **{c: num(format="%.1f%%") for c in show.columns if c.endswith("%")},
        "Sharpe": num(format="%.2f"), "Calmar": num(format="%.2f")})
    st.caption(f"**{INDEX_ONLY}** follows the same signals, weights and dates, but buys the Nifty 100, Midcap 100 and "
               "Smallcap 100 indices (dividends included) and GOLDBEES instead of funds. "
               f"**Nifty 500 TRI** is bought once and held. **{tax.TEXT}**, on the day of the sale. Every line shows "
               "what is left after tax if all of it is sold on that day. "
               f"Tax paid on sales so far by the MF portfolio: {inr(trades['Tax'].sum())}.")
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
                                "Amount": num("Amount (₹)", format="%.0f"), "Return %": num(format="%.1f%%"),
                                "Gain": num("Gain (₹)", format="%.0f"), "Tax": num("Tax (₹)", format="%.0f")})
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
            f"- **Too few schemes with an edge above {mf_zone.MIN_EDGE:g}?** Then an edge above {mf_zone.MIN_EDGE_MORE:g} in {mf_zone.LOOKBACK_MORE} months is enough. One scheme never fills two parts; the money of a part still left over waits as cash, without a return, until a scheme passes. The index is never bought.\n"
            f"- **Held more than {MAX_YEARS} year?** The scheme is swapped for a new one that passes the same limits. If none passes, it is kept and checked again every month.\n"
            "- **A high edge can rest on very few months.** A zone that never lost scores 5 even with one month in it.\n"
            f"- **{tax.TEXT}.** Oldest units are sold first. Losses do not lower the tax on other gains, and the yearly "
            "tax-free amount, cess and surcharge are not counted. The same rates are used for every year, also the past.\n"
            "- **Exit load is not counted**, and this method sells often.\n"
            "- **Gold is GOLDBEES**, because the project has no gold fund data.\n"
            "- **Not advice.** This replays past data.")


if __name__ == "__main__":
    st.set_page_config(page_title="MF Portfolio", layout="wide")
    render()