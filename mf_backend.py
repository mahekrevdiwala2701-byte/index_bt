"""Tab: MF Backend (internal, never for clients). Pick any date and see everything behind the MF portfolio on it:
prices, the 6 ratios, votes, weights, fund scores, trades, units, NAVs and value. The Excel has every date.

Nothing is decided here. Every rule and number comes from the code that runs the portfolio (common.py,
dashboard.py, portfolio.py, mf_zone.py, mf_portfolio.py); this page only shows it.
"""
import io
import logging
from datetime import date

import numpy as np
import pandas as pd
import requests
import streamlit as st

import mf_portfolio as mfp
import mf_rank
import mf_zone
import tax
from common import BUY_RULES, CHANNEL_WIDTH, GOLD_SHEET_ID, MA_PERIOD, RSI_PERIOD
from dashboard import INDICES, POINTS, RATIOS, TIE_ORDER, WEIGHT_SCHEMES, changed_signals, label, scores, signals_for
from portfolio import TRI_FILE, build_targets, inr, rebalance_bars

GOLD_DAILY_GID = 0          # daily GOLDBEES tab in the gold Google Sheet
SHOWN = {"Nifty": "Nifty 100", "Midcap": "Midcap 100", "Smallcap": "Smallcap 100", "Gold": "Gold (GOLDBEES)"}
# what is shown for each of the 6 ratios, in this order
PARTS = ["First price", "Second price", "Ratio", "RSI", "Regression line", "Lower channel", "Upper channel",
         "Ratio − lower", "Upper − ratio", "Signal this week", "Signal held", "Vote for first"]


# ---------------------------------------------------------------- calculation

def daily_gold(weekly: pd.Series) -> pd.Series:
    """Daily gold price. If the daily tab cannot be read, the weekly price is used."""
    try:
        r = requests.get(f"https://docs.google.com/spreadsheets/d/{GOLD_SHEET_ID}/export",
                         params={"format": "csv", "gid": GOLD_DAILY_GID}, timeout=30)
        r.raise_for_status()
        d = pd.read_csv(io.StringIO(r.content.decode("utf-8")), header=None, names=range(26), dtype=str)[[0, 1]]
        s = pd.Series(pd.to_numeric(d[1].str.replace(",", "", regex=False), errors="coerce").to_numpy(),
                      index=pd.to_datetime(d[0], format="mixed", errors="coerce").dt.normalize())
        s = s[s.index.notna() & s.notna()]
        s = s[~s.index.duplicated(keep="last")].sort_index()
        both = pd.concat([weekly, s], axis=1, join="inner")
        if len(both) < 0.9 * len(weekly) or ((both.iloc[:, 0] / both.iloc[:, 1] - 1).abs() > 0.01).any():
            raise ValueError("daily and weekly gold prices do not agree")
        return pd.concat([s[~s.index.isin(weekly.index)], weekly]).sort_index()
    except Exception:                                            # noqa: BLE001
        logging.exception("MF Backend: daily gold not available, weekly prices used")
        return weekly


def weekly_table(prices: pd.DataFrame, data: dict, first: int, lag: int, rank_w: tuple) -> pd.DataFrame:
    """One row per week: prices, the 6 ratios in the signal week, votes, ranks and weights."""
    rows, before = [], None
    for i in range(first, len(prices)):
        j = i - lag                                             # the week whose signals are read
        signals, _ = signals_for(data, prices["Date"].iloc[j])
        row = {"Week (trade day)": prices["Date"].iloc[i], "Signal week": prices["Date"].iloc[j]}
        row |= {f"{SHOWN[n]} price": prices[n].iloc[i] for n in INDICES}
        week = prices["Date"].iloc[j].to_period("W")
        for title, (name, a, b, *_) in RATIOS.items():
            d = data[title]
            r = d.iloc[int(d["Date"].searchsorted(week.start_time + pd.Timedelta(days=7))) - 1]
            held = signals[title]
            values = [prices[a].iloc[j], prices[b].iloc[j], r["Ratio"], r["RSI"], r["Regression line"], r["Lower channel"],
                      r["Upper channel"], r["Ratio - Lower channel"], r["Upper channel - Ratio"], r["Signal"].upper(),
                      label(held), POINTS[held] if held else np.nan]
            row |= {f"{name}: {p}": v for p, v in zip(PARTS, values)}
        ready = all(signals.values())
        votes = scores(signals) if ready else {}
        order = sorted(INDICES, key=lambda n: (-votes[n], TIE_ORDER.index(n))) if ready else []
        changes = changed_signals(before, signals) if ready else []
        row["What changed"] = ("First buy" if before is None else ", ".join(changes)) if ready else "Some signals missing"
        for n in INDICES:
            row |= {f"{SHOWN[n]} votes": votes.get(n), f"{SHOWN[n]} rank": order.index(n) + 1 if ready else None,
                    f"{SHOWN[n]} weight %": rank_w[order.index(n)] if ready else None}
        if ready:
            before = signals
        rows.append(row)
    return pd.DataFrame(rows)


@st.cache_data(ttl=3600, show_spinner="Working out every date...", max_entries=10)
def compute(start: date, end: date, amount: float, rank_w: tuple, cost: float, lag: int, basis: str, load_no: int,
            stamp: tuple) -> dict:
    prices, data, _ = mfp.index_inputs()
    prices = prices[prices["Date"] <= pd.Timestamp(end)].reset_index(drop=True)
    targets, _ = build_targets(data, prices, rebalance_bars(prices["Date"], pd.Timestamp(start), 0), lag,
                               only_on_change=True, rank_w=rank_w)
    if not targets:
        raise ValueError("no week with all 6 signals between these dates")
    px = mfp.Prices(prices)
    span = (start, end)
    eq, trades, _ = mfp.run(px, targets, mfp.zone_picker(basis, span), cost, amount)

    # trades with price and units
    t = trades.copy()
    t["Price / NAV"] = [px.get(i, s)[b] for i, s, b in zip(t["Index"], t["Scheme"], t["_bar"])]
    paid_in = np.where(t["Scheme"].eq(mfp.CASH), 1.0, 1 - cost)           # moving waiting cash costs nothing
    t["Units"] = np.where(mfp.money_in(t["Action"]), paid_in, -1) * t["Amount"] / t["Price / NAV"]
    t.loc[t["Action"].eq(mfp.KEEP), "Units"] = 0.0                         # the old scheme is held: nothing is bought or sold
    t["Portfolio value"] = t["Date"].map(eq)

    # the same holdings, valued on every trading day
    tri = {n: pd.read_csv(TRI_FILE.parent / f, parse_dates=["Date"]).dropna().drop_duplicates("Date", keep="last")
           .set_index("Date")["TRI"].astype(float).sort_index() for n, f in mfp.INDEX_TRI.items()}
    gold = daily_gold(prices.set_index("Date")["Gold"].astype(float))
    days = tri["Nifty"].loc[eq.index[0]:eq.index[-1]].index.union(eq.index)
    parts = []
    for (index, scheme), g in mfp.moves(t).groupby(["Index", "Scheme"], sort=False):
        s = mfp.daily_price(px, index, scheme, tri, gold)
        units, paid, part, first_buy, state = 0.0, 0.0, 0, None, {}
        for r in g.sort_values("_bar", kind="stable").itertuples(index=False):
            change, price = r[g.columns.get_loc("Units")], r[g.columns.get_loc("Price / NAV")]
            if change > 0:
                first_buy = r[0] if units <= 1e-7 else first_buy
                units, paid = units + change, paid + change * price
            else:
                paid *= max(0.0, 1 + change / units)
                units = units + change if units + change > 1e-7 else 0.0
            size = r[g.columns.get_loc("Part %")]
            part += size if change > 0 else -size
            state[r[0]] = (part, units, paid / units if units else np.nan, first_buy)
        d = pd.DataFrame.from_dict(state, orient="index", columns=["Part %", "Units", "Average buy price", "Held since"])
        d = d.reindex(days, method="ffill")
        d["Price / NAV"] = s.reindex(days, method="ffill")
        d["Tax if sold"] = mfp.replay(g, d["Price / NAV"].fillna(0.0), px.get(index, scheme), cost)["Tax if sold"]
        d = d[d["Units"] > 0]
        parts.append(d.assign(Index=index, Scheme=scheme).rename_axis("Date").reset_index())
    h = pd.concat(parts, ignore_index=True)
    h["Value"] = h["Units"] * h["Price / NAV"]
    market = h.groupby("Date")["Value"].sum()
    value = market - h.groupby("Date")["Tax if sold"].sum()     # after tax, as in mf_portfolio.run
    if (value.reindex(eq.index) / eq - 1).abs().max() > 1e-6:
        raise ValueError("the daily holdings do not add up to the portfolio value")
    h["Weight %"] = h["Value"] / h["Date"].map(market) * 100
    h["Return %"] = (h["Price / NAV"] / h["Average buy price"] - 1) * 100
    h["_o"] = h["Index"].map(INDICES.index)
    h = h.sort_values(["Date", "_o", "Value"], ascending=[True, True, False]).drop(columns="_o").reset_index(drop=True)
    h["Index"] = h["Index"].map(SHOWN)
    h = h[["Date", "Index", "Scheme", "Part %", "Held since", "Units", "Average buy price", "Price / NAV", "Value", "Tax if sold", "Weight %", "Return %"]]

    daily = pd.DataFrame({"Portfolio value": value, "Before tax due": market, "Day change %": value.pct_change() * 100,
                          "Growth since start %": (value / amount - 1) * 100})
    daily["Below previous high %"] = (value / value.cummax() - 1) * 100
    for n in INDICES:
        s = gold if n == "Gold" else tri[n]
        daily[SHOWN[n] + ("" if n == "Gold" else " TRI")] = s.reindex(days, method="ffill")
    t["Index"] = t["Index"].map(SHOWN)
    t = t[["Date", "Action", "Index", "Scheme", "Part %", "Price / NAV", "Units", "Amount", "Portfolio value", "Bought on", "Return %", "Gain", "Held for", "Tax", "Reason", "_bar"]]
    return {"weekly": weekly_table(prices, data, min(targets), lag, rank_w), "trades": t, "holdings": h,
            "daily": daily.rename_axis("Date").reset_index()}


def rules_text(rank_w: tuple, lag: int, basis: str, cost: float) -> list:
    """[(step, rule)]: written from the settings in the code, so it stays right when they change."""
    out = [("1. Prices", "Weekly closes of Nifty 100, Midcap 100, Smallcap 100 and GOLDBEES. Only weeks in which all four have a price are used."),
           ("2. Six ratios", "Ratio = first price ÷ second price × scale. The scale matters: the distances in the signal rules are measured in these ratio units. "
            "Pairs: " + ", ".join(f"{v[0]} (× {BUY_RULES[t].get('scale', 100):g})" for t, v in RATIOS.items()) + "."),
           ("3. RSI", f"{RSI_PERIOD}-week Wilder RSI of the ratio. (Its {MA_PERIOD}-week average is shown on the ratio pages but decides nothing.)"),
           ("4. Channel", f"A straight regression line is fitted on the whole history of the ratio. Upper and lower channel = line ± {CHANNEL_WIDTH:g} × "
            "standard deviation of (ratio − line). The line uses all weeks, including later ones.")]
    for t, (name, *_) in RATIOS.items():
        r = BUY_RULES[t]
        out.append((f"5. Signal {name}", f"BUY when RSI < {r['rsi']} and (ratio − lower channel) < {r['diff']}. SELL when RSI > {r['sell_rsi']} and "
                    f"(upper channel − ratio) < {r['sell_diff']}. Otherwise AVOID. Without an RSI yet, only the distance is checked."))
    out += [("6. Held signal", "AVOID is ignored: each ratio keeps its last BUY or SELL until the opposite one appears."),
            ("7. Votes", "BUY = +1 for the first asset and −1 for the second. SELL = the opposite. The votes of all 6 ratios are added for each asset."),
            ("8. Weights", f"Assets are ranked by votes. 1st to 4th get {' / '.join(f'{w}%' for w in rank_w)}. Same votes: "
             + ", then ".join(SHOWN[n] for n in TIE_ORDER) + "."),
            ("9. When it trades", "Signals are checked every week. It trades only when one of the 6 held signals changed, "
             + (f"{lag} week after the signal." if lag else "in the signal week itself.")),
            ("10. IR of a fund", "TE = √(standard deviation of the daily log-return difference between fund and index over 1 year) × 252. "
             "IR = (fund 1-year return − index 1-year return) × 100 ÷ TE × 100. Index: "
             + ", ".join(f"{c} = {b}" for c, b in mf_rank.BENCH_NAME.items()) + "."),
            ("11. Sigma of a fund", "Standard deviation of the fund's own IR, " + ("up to that day." if basis == mf_zone.KNOWN else "over its whole history (includes later data).")),
            ("12. Zones", "IR and sigma are averaged per fund and month, then placed in a grid. IR zones: " + ", ".join(mf_zone.IR_LABELS)
             + ". Sigma zones: " + ", ".join(mf_zone.SIGMA_LABELS) + "."),
            ("13. Edge of a zone", "Share of fund-months that beat the index over the next year × average gain ÷ average loss. "
             f"A zone that never lost counts gain ÷ loss as {mf_zone.NO_LOSS:g}. An empty zone scores 0."),
            ("14. Months used for the edge", "Only months whose 1-year result was already known on the buy date." if basis == mf_zone.KNOWN else
             "Every month between the Start and End date. This includes results from after the buy, so the back-test looks better than real life."),
            ("15. Which fund is bought", f"Each fund gets its best edge of the last {mf_zone.LOOKBACK} months. Highest edge wins; ties go to the higher sigma-row total, then "
             f"IR-column total, then bigger AUM (today's AUM is used for every date). Funds with an edge above {mf_zone.MIN_EDGE:g} come first. "
             f"If there are too few, an edge above {mf_zone.MIN_EDGE_MORE:g} in {mf_zone.LOOKBACK_MORE} months is enough. "
             "One fund never fills two parts. The index is never bought: when a signal buys a part and no other fund passes, the old fund (or gold) is not sold. "
             "It is held (KEEP SCHEME in the trades), checked every month, and sold only when a new fund passes. "
             "Only on the very first buy, with no old fund to hold, the money waits as cash."),
            ("16. How many funds", "The weight of an index is split into parts and every part is a different fund: "
             + "; ".join(f"{w}% = {' + '.join(f'{p}%' for p in mfp.parts_of(w / 100))}" for w in rank_w if w)
             + ". The best fund gets the first part, the second best the next one. Gold is always one GOLDBEES holding."),
            ("17. Weight goes up", "Only the missing parts are bought, each in a new fund. Funds already held are not touched. "
             "Money from the parts sold that day is shared between the new parts in proportion to their size."),
            ("18. Weight goes down", "Whole parts are sold until the parts of the new weight are left. If there is a choice between funds with "
             "the same part, the oldest goes first (FIFO); if they were bought on the same day, the one with the lower return goes. Exception: "
             + ", ".join(f"{a}% → {b}%" for a, b in sorted(mfp.LOW_RETURN_FIRST)) + " always sells the one with the lower return since it was bought. "
             "A part that still waits for a fund goes before any fund picked for that index."),
            ("19. How long a fund is held", f"After {mfp.MAX_YEARS} year, if no signal has sold it by then, it is swapped for the best new fund that passes step 15. "
             "Only that part moves; nothing else is rebalanced. If no new fund passes, the old one is held and "
             "checked again every month until one does. Gold is not replaced."),
            ("20. Prices used for trades", "Fund NAV (regular plan, growth), GOLDBEES price or index TRI on the last trading day of the week. "
             + (f"Cost {cost:.2%} on every rupee traded." if cost else "No costs or exit load.")),
            ("21. Tax", f"{tax.TEXT}. It is paid on the day of the sale, and only the money left is invested again. Oldest units are sold first. "
             "A loss pays no tax and does not lower the tax on other gains. The yearly tax-free amount, cess and surcharge are not counted. "
             "Portfolio value = market value minus the tax due if everything is sold that day.")]
    return out


# ---------------------------------------------------------------- Excel

def to_excel(res: dict, look: date, amount: float, rules: list, basis: str, span: tuple) -> bytes:
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="xlsxwriter", datetime_format="dd-mmm-yyyy") as xw:
        book = xw.book
        book.formats[0].set_font_name("Arial")
        book.formats[0].set_font_size(10)
        F = lambda **k: book.add_format({"font_name": "Arial", "font_size": 10, **k})                 # noqa: E731
        head = F(bold=True, bg_color="#1F3A5F", font_color="white", text_wrap=True, valign="vcenter", align="center")
        day, num, big, txt = F(num_format="dd-mmm-yyyy", align="left"), F(num_format="#,##0.00"), F(num_format="#,##0"), F(align="left", indent=1)
        four, wrap, bold, title = F(num_format="#,##0.0000"), F(text_wrap=True, valign="top"), F(bold=True), F(bold=True, font_size=14)
        note, enter = F(font_color="#475569"), F(num_format="dd-mmm-yyyy", bg_color="#FFFF00", font_color="#0000FF", border=1, bold=True, align="left")
        top = book.add_worksheet("Look up a date")
        ws = book.add_worksheet("Logic")
        ws.set_column(0, 0, 28), ws.set_column(1, 1, 125)
        for r, (a, b) in enumerate([("Step", "Rule"), *rules]):
            ws.write(r, 0, a, F(bold=True, valign="top") if r else head), ws.write(r, 1, b, wrap if r else head)
        ws.freeze_panes(1, 0)

        def sheet(name, d, wide=None, formats=None):
            w = book.add_worksheet(name)
            w.set_row(0, 45)
            for k, c in enumerate(d.columns):
                s = d[c]
                f = (formats or {}).get(c) or (day if pd.api.types.is_datetime64_any_dtype(s) else num if pd.api.types.is_float_dtype(s) else txt)
                w.write(0, k, c, head)
                w.set_column(k, k, (wide or {}).get(c, 13), f)
                for r, v in enumerate(s, 1):
                    if v is None or pd.isna(v):
                        continue
                    if isinstance(v, pd.Timestamp):
                        w.write_datetime(r, k, v.to_pydatetime(), day)
                    elif isinstance(v, str):
                        w.write_string(r, k, v, f)
                    else:
                        w.write_number(r, k, float(v), f)
            w.freeze_panes(1, 1)
            w.autofilter(0, 0, len(d), len(d.columns) - 1)

        wk, h, dv = res["weekly"], res["holdings"], res["daily"]
        t = res["trades"].drop(columns="_bar")
        sheet("Weekly signals", wk, {"What changed": 45})
        sheet("Trades", t, {"Scheme": 38, "Reason": 110, "Index": 18}, {"Price / NAV": four, "Units": four, "Amount": big, "Portfolio value": big, "Gain": big, "Tax": big})
        sheet("Daily holdings", h, {"Scheme": 38, "Index": 18}, {"Price / NAV": four, "Average buy price": four, "Units": four, "Value": big, "Tax if sold": big})
        sheet("Daily value", dv, None, {"Portfolio value": big, "Before tax due": big})
        rank = []
        back = {v: k for k, v in SHOWN.items()}
        for d, i in res["trades"].loc[res["trades"]["Action"].eq("BUY"), ["Date", "Index"]].drop_duplicates().itertuples(index=False):
            if back[i] in mfp.CATEGORY:
                q = mf_zone.rank_schemes(mfp.CATEGORY[back[i]], d, basis, span).copy()
                q.insert(0, "Category", mfp.CATEGORY[back[i]]), q.insert(0, "Buy date", d)
                got = t[t["Date"].eq(d) & t["Action"].eq("BUY") & t["Index"].eq(i) & ~t["Scheme"].isin(mfp.INDEX_FUND.values())]
                q.insert(3, "Bought", np.where(q["Scheme"].isin(got["Scheme"]), "Yes", ""))
                q.insert(4, "Part %", q["Scheme"].map(got.groupby("Scheme")["Part %"].sum()))
                rank.append(q)
        if rank:
            sheet("Fund ranking", pd.concat(rank, ignore_index=True), {"Scheme": 38})
        z = book.add_worksheet("Zone edges")
        z.set_column(0, 0, 18), z.set_column(1, 12, 11)
        r = 0
        for c in mfp.CATEGORY.values():
            known = basis == mf_zone.KNOWN
            g = mf_zone.zone_scores(c, pd.Timestamp(span[1]) if known else None, basis, span, mf_zone.data_stamp())
            z.write(r, 0, f"{c}: edge of every zone" + (" (as known on the end date)" if known else ""), title)
            for k, x in enumerate(["Sigma \\ IR", *g.columns]):
                z.write(r + 1, k, x, head)
            for a, (s, line) in enumerate(g.iterrows(), r + 2):
                z.write(a, 0, s, bold)
                for k, v in enumerate(line, 1):
                    z.write_number(a, k, float(v), num)
            r += len(g) + 4

        # ---- look-up sheet: formulas over the sheets behind it
        nw, nt, nh, nd = len(wk) + 1, len(t) + 1, len(h) + 1, len(dv) + 1
        col = lambda d, c: __import__("xlsxwriter").utility.xl_col_to_name(d.columns.get_loc(c))     # noqa: E731
        W = lambda c: f"INDEX('Weekly signals'!${col(wk, c)}$2:${col(wk, c)}${nw},$H$4)"             # noqa: E731
        V = lambda c: f"INDEX('Daily value'!${col(dv, c)}$2:${col(dv, c)}${nd},$H$3)"                # noqa: E731
        top.set_column(0, 0, 26), top.set_column(1, 1, 38), top.set_column(2, 11, 15)
        top.write(0, 0, "Everything behind the portfolio on any date", title)
        top.write(1, 0, f"Type a date in the yellow cell, from {dv['Date'].iloc[0]:%d-%b-%Y} to {dv['Date'].iloc[-1]:%d-%b-%Y}. "
                        f"If it was a holiday, the trading day before it is shown. Money invested: ₹{amount:,.0f}.", note)
        top.write(2, 0, "Date", bold), top.write_datetime(2, 1, pd.Timestamp(look).to_pydatetime(), enter)
        top.data_validation(2, 1, 2, 1, {"validate": "date", "criteria": "between", "minimum": dv["Date"].iloc[0].to_pydatetime(),
                                         "maximum": dv["Date"].iloc[-1].to_pydatetime(), "error_title": "Date not in this file",
                                         "error_message": "Please type a date inside the range shown above."})
        hidden = F(font_color="#94A3B8")
        top.write(2, 6, "Daily row", hidden), top.write_formula(2, 7, f"=MATCH($B$3,'Daily value'!$A$2:$A${nd},1)", hidden)
        top.write(3, 6, "Weekly row", hidden), top.write_formula(3, 7, f"=MATCH($B$3,'Weekly signals'!$A$2:$A${nw},1)", hidden)
        top.write(4, 6, "First holding", hidden), top.write_formula(4, 7, f"=MATCH($B$4,'Daily holdings'!$A$2:$A${nh},0)", hidden)
        top.write(5, 6, "Holdings", hidden), top.write_formula(5, 7, f"=COUNTIF('Daily holdings'!$A$2:$A${nh},$B$4)", hidden)
        top.write(6, 6, "Last trade row", hidden), top.write_formula(6, 7, f"=MATCH($B$3,Trades!$A$2:$A${nt},1)", hidden)
        for r, (n, f, fmt) in enumerate([("Trading day shown", V("Date"), day), ("Portfolio value (₹)", V("Portfolio value"), F(num_format="#,##0", align="left")),
                                         ("Growth since start %", V("Growth since start %"), F(num_format="#,##0.00", align="left")),
                                         ("Last weekly check", W("Week (trade day)"), day), ("Signals read from week", W("Signal week"), day),
                                         ("What changed that week", f'IF({W("What changed")}=0,"Nothing, so no signal trade",{W("What changed")})', txt)], 3):
            top.write(r, 0, n, bold), top.write_formula(r, 1, "=" + f, fmt)
        r = 10
        top.write(r, 0, "1. The six ratios", title)
        top.write(r, 1, "Prices are from the signal week. Gap = ratio − lower for BUY, upper − ratio for SELL. Vote for second = the opposite.", note)
        for k, x in enumerate(["Pair", "Rule", *PARTS]):
            top.write(r + 1, k, x, head)
        top.set_column(12, 13, 13), top.set_row(r + 1, 32)
        for a, (tt, (name, *_)) in enumerate(RATIOS.items(), r + 2):
            q = BUY_RULES[tt]
            top.write(a, 0, name, bold)
            top.write(a, 1, f"BUY: RSI<{q['rsi']}, gap<{q['diff']}. SELL: RSI>{q['sell_rsi']}, gap<{q['sell_diff']}", F(font_size=9))
            for k, x in enumerate(PARTS, 2):
                top.write_formula(a, k, "=" + W(f"{name}: {x}"), big if x == "Vote for first" else num)
        r = 20
        top.write(r, 0, "2. Votes and weights", title)
        for k, x in enumerate(["Asset", "Weekly close on the trade day", "Votes", "Rank", "Signal weight %"]):
            top.write(r + 1, k, x, head)
        for a, n in enumerate(INDICES, r + 2):
            top.write(a, 0, SHOWN[n], bold)
            for k, (x, f) in enumerate([("price", num), ("votes", F(num_format="+0;-0;0")), ("rank", big), ("weight %", big)], 1):
                top.write_formula(a, k, "=" + W(f"{SHOWN[n]} {x}"), f)
        r = 28
        top.write(r, 0, "3. What was held, with prices", title)
        cols = [c for c in h.columns if c != "Date"]
        for k, x in enumerate(cols):
            top.write(r + 1, k, x, head)
        slots = max(8, int(h.groupby("Date").size().max()))
        for a in range(slots):
            for k, x in enumerate(cols):
                f = {"Held since": day, "Units": four, "Average buy price": four, "Price / NAV": four, "Value": big, "Tax if sold": big}.get(x, num if k > 1 else txt)
                top.write_formula(r + 2 + a, k, f"=IF({a}<$H$6,INDEX('Daily holdings'!${col(h, x)}$2:${col(h, x)}${nh},$H$5+{a}),\"\")", f)
        r += slots + 3
        top.write(r, 0, "4. Latest trades up to this date, newest first", title)
        cols = [c for c in t.columns if c not in ("Portfolio value", "Bought on")]
        order = ["Date", "Scheme", "Action", "Index", "Part %", "Price / NAV", "Units", "Amount", "Return %", "Tax", "Reason"]
        for k, x in enumerate(order):
            top.write(r + 1, k, x, head)
        for a in range(12):
            for k, x in enumerate(order):
                f = {"Date": day, "Units": four, "Price / NAV": four, "Amount": big, "Tax": big, "Return %": F(num_format="#,##0.00;-#,##0.00;")}.get(x, txt)
                top.write_formula(r + 2 + a, k, f"=IF({a}<$H$7,INDEX(Trades!${col(t, x)}$2:${col(t, x)}${nt},$H$7-{a}),\"\")", f)
        top.freeze_panes(3, 0)
        top.activate()
    return bio.getvalue()


# ---------------------------------------------------------------- page

@st.fragment                                    # a click here does not rerun the other tabs
def render(oldest_first: bool = True) -> None:
    st.title("MF Backend")
    st.caption("Internal. Enter a date to see every price, signal, vote, weight, fund score and trade behind the MF portfolio on it.")
    try:
        prices, _, load_no = mfp.index_inputs()
    except Exception as e:                                       # noqa: BLE001
        st.error(f"Could not load the index data: {e}")
        return
    last = min(prices["Date"].iloc[-1].date(), mf_zone.last_ir_day())
    c = st.columns(5)
    start = c[0].date_input("Start date", mfp.HISTORY_START, min_value=mfp.HISTORY_START, max_value=last, format="DD/MM/YYYY", key="mfb_start")
    end = c[1].date_input("End date", last, min_value=mfp.HISTORY_START, max_value=last, format="DD/MM/YYYY", key="mfb_end")
    amount = c[2].number_input("Amount invested (₹)", min_value=1000, value=100000, step=10000, key="mfb_amount")
    rank_w = WEIGHT_SCHEMES[c[3].selectbox("Weights", list(WEIGHT_SCHEMES), key="mfb_scheme")]
    cost = c[4].number_input("Cost per trade (%)", 0.0, 5.0, 0.0, 0.05, key="mfb_cost") / 100
    basis = st.radio("Zone scores from", [mf_zone.WHOLE, mf_zone.KNOWN], horizontal=True, key="mfb_basis",
                     help="The first option is what the client page uses now. It also uses results from after each buy date.")
    lag = 1
    if (end - start).days < 60:
        st.warning("Please choose an end date at least 2 months after the start date.")
        return
    try:
        res = compute(start, end, amount, rank_w, cost, lag, basis, load_no, mf_zone.data_stamp())
    except Exception as e:                                       # noqa: BLE001
        logging.exception("MF Backend")
        st.error(f"Could not work this out: {e}")
        return
    wk, h, t, dv = res["weekly"], res["holdings"], res["trades"], res["daily"]
    first, final = dv["Date"].iloc[0].date(), dv["Date"].iloc[-1].date()

    st.divider()
    left, right = st.columns([1, 3], vertical_alignment="bottom")
    if not first <= st.session_state.get("mfb_look", final) <= final:
        st.session_state.pop("mfb_look", None)                   # the dates above changed: the old choice is outside them
    look = left.date_input("Show everything on", final, min_value=first, max_value=final, format="DD/MM/YYYY", key="mfb_look")
    day = pd.Timestamp(look)
    v = dv[dv["Date"] <= day].iloc[-1]
    w = wk[wk["Week (trade day)"] <= day].iloc[-1]
    right.markdown(f"**{v['Date']:%d %b %Y}**: portfolio value after tax **{inr(v['Portfolio value'])}** ({v['Growth since start %']:+.1f}% since start). "
                   f"Last weekly check: {w['Week (trade day)']:%d %b %Y}, using signals of {w['Signal week']:%d %b %Y}.")
    num, dcol = st.column_config.NumberColumn, st.column_config.DateColumn

    st.subheader("1. The six ratios")
    rows = []
    for title, (name, a, b, *_) in RATIOS.items():
        q = BUY_RULES[title]
        rows.append({"Pair": name, **{p: w[f"{name}: {p}"] for p in PARTS},
                     "BUY rule": f"RSI < {q['rsi']} and ratio − lower < {q['diff']}", "SELL rule": f"RSI > {q['sell_rsi']} and upper − ratio < {q['sell_diff']}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={p: num(format="%.2f") for p in PARTS[:9]} | {"Vote for first": num(format="%+d")})
    st.caption("Prices and ratios are from the signal week. The held signal is the last BUY or SELL; it gives the vote.")

    st.subheader("2. Votes and weights")
    st.dataframe(pd.DataFrame([{"Asset": SHOWN[n], "Weekly close": w[f"{SHOWN[n]} price"], "Votes": w[f"{SHOWN[n]} votes"],
                                "Rank": w[f"{SHOWN[n]} rank"], "Weight %": w[f"{SHOWN[n]} weight %"]} for n in INDICES]),
                 hide_index=True, width="stretch", column_config={"Weekly close": num(format="%.2f"), "Votes": num(format="%+d")})
    st.caption(f"Changed that week: {w['What changed'] or 'nothing, so no signal trade'}.")

    st.subheader("3. What is held, with prices")
    st.dataframe(h[h["Date"] == v["Date"]].drop(columns="Date"), hide_index=True, width="stretch", column_config={
        "Held since": dcol(format="DD/MM/YYYY"), "Units": num(format="%.4f"), "Average buy price": num(format="%.4f"),
        "Price / NAV": num(format="%.4f"), "Value": num("Value (₹)", format="%.0f"), "Tax if sold": num("Tax if sold (₹)", format="%.0f"), "Weight %": num(format="%.1f"), "Return %": num(format="%.1f")})

    st.caption("Part % is the size the fund was bought for; Weight % is what it has grown or shrunk to. "
               + "; ".join(f"{w}% = {' + '.join(map(str, mfp.parts_of(w / 100)))}" for w in rank_w if w) + ". Gold is one holding.")

    st.subheader("4. Trades up to this date")
    st.dataframe(t[t["Date"] <= day].drop(columns="_bar").iloc[::-1], hide_index=True, width="stretch", height=300, column_config={
        "Date": dcol(format="DD/MM/YYYY"), "Bought on": dcol(format="DD/MM/YYYY"), "Price / NAV": num(format="%.4f"),
        "Units": num(format="%.4f"), "Amount": num("Amount (₹)", format="%.0f"), "Portfolio value": num(format="%.0f"),
        "Return %": num(format="%.1f"), "Gain": num("Gain (₹)", format="%.0f"), "Tax": num("Tax (₹)", format="%.0f")})

    st.subheader(f"5. Fund scores on {w['Week (trade day)']:%d %b %Y}")
    span = (start, end)
    for tab, cat in zip(st.tabs(list(mfp.CATEGORY.values())), mfp.CATEGORY.values()):
        q = mf_zone.rank_schemes(cat, w["Week (trade day)"], basis, span)
        tab.dataframe(q, hide_index=True, width="stretch", height=320, column_config={
            x: num(format="%.2f") for x in ("IR", "Sigma", "Zone score", "σ row total", "IR column total", *mf_zone.EDGE_COLUMNS)}
            | {"AUM (₹ crore)": num(format="%.0f")})
        with tab.expander("Edge of every zone"):
            st.dataframe(mf_zone.styled_scores(mf_zone.zone_scores(cat, w["Week (trade day)"] if basis == mf_zone.KNOWN else None, basis, span,
                                                                   mf_zone.data_stamp())), width="stretch")

    rules = rules_text(rank_w, lag, basis, cost)
    st.subheader("6. All the rules, in order")
    st.table(pd.DataFrame(rules, columns=["Step", "Rule"]).set_index("Step"))

    st.subheader("Every date in one Excel")
    key = (start, end, amount, rank_w, cost, basis, look, load_no)
    if st.button("Prepare the Excel", key="mfb_make"):
        with st.spinner("Writing every date..."):
            st.session_state["mfb_xlsx"] = (key, to_excel(res, look, amount, rules, basis, span))
    if st.session_state.get("mfb_xlsx", (None,))[0] == key:
        st.download_button("Download the Excel", st.session_state["mfb_xlsx"][1], "mf_portfolio_backend.xlsx", key="mfb_dl", type="primary")
    st.caption("Its first sheet has a yellow date cell: type any date and the prices, signals, weights, holdings and trades of that date appear.")