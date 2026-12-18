"""Signal Dashboard.

Inside the app:   app.py imports this file and calls render()
On its own:       streamlit run dashboard.py

How a row is built (one row per year from the chosen start date, e.g. 01/04/2018, 01/04/2019 ...):
  1. Take the weekly BUY / AVOID signal of each of the 3 ratios for that week.
     If none of them says BUY, go back to the nearest earlier week that had a BUY.
  2. Count how many ratios gave a BUY within a few days of that signal week ("near each other").
  3. If enough of them did (default 3 of 3), the signals alone can't be trusted to order the indices,
     so look 1 year forward from the signal week (01/04/2018 -> 01/04/2019): the index with the
     highest return gets the highest weight (3 indices -> 50% / 33% / 17%).
  4. Otherwise use the plain rule: BUY on A/B means A +1 and B -1, then add up.

Only results are shown here. The main data stays on the other tabs.
"""
from datetime import date

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import LARGECAP_GID, MIDCAP_GID, SMALLCAP_GID, build_ratio, load_index, make_signal

# ratio name in common.py: (table heading, first index, second index, gids)
RATIOS = {
    "Midcap 100 / Smallcap 100": ("Midcap/Smallcap", "Midcap", "Smallcap", MIDCAP_GID, SMALLCAP_GID),
    "Nifty 100 / Nifty Midcap 100": ("Nifty/Midcap", "Nifty", "Midcap", LARGECAP_GID, MIDCAP_GID),
    "Nifty100 / Nifty Smallcap100": ("Nifty/Smallcap", "Nifty", "Smallcap", LARGECAP_GID, SMALLCAP_GID),
}
INDICES = ["Nifty", "Midcap", "Smallcap"]
INDEX_GID = {"Nifty": LARGECAP_GID, "Midcap": MIDCAP_GID, "Smallcap": SMALLCAP_GID}
INDEX_COLOUR = {"Nifty": "#3b82f6", "Midcap": "#f59e0b", "Smallcap": "#10b981"}
COLOURS = {"Overweight": "background-color: #bbf7d0; color: #14532d",
           "Moderate": "background-color: #fef08a; color: #713f12",
           "Underweight": "background-color: #fecaca; color: #7f1d1d"}


# ----------------------------------------------------------------------------------------
# Signals (same rules as before)
# ----------------------------------------------------------------------------------------
def scores(signals: dict) -> dict:
    """BUY: first index +1, second -1. AVOID: the reverse. Then add up."""
    score = dict.fromkeys(INDICES, 0)
    for title, signal in signals.items():
        _, first, second = RATIOS[title][:3]
        point = 1 if signal == "buy" else -1
        score[first] += point
        score[second] -= point
    return score


def rating_from_score(score: dict) -> dict:
    return {name: "Overweight" if s > 0 else "Underweight" if s < 0 else "Moderate"
            for name, s in score.items()}


def signal_on(df: pd.DataFrame, day: pd.Timestamp):
    """Signal for the week containing the day, or None if that data is missing."""
    upto = df[df["Date"].dt.to_period("W") <= day.to_period("W")]
    if upto.empty or (day - upto["Date"].iloc[-1]).days > 10:
        return None
    return upto["Signal"].iloc[-1]


def last_buy(data: dict, day: pd.Timestamp):
    """Latest week, on or before the day, where any ratio gave BUY. None if never."""
    found = []
    for df in data.values():
        buys = df[(df["Signal"] == "buy") & (df["Date"].dt.to_period("W") <= day.to_period("W"))]
        if not buys.empty:
            found.append(buys["Date"].iloc[-1])
    return max(found) if found else None


def buys_near(data: dict, day: pd.Timestamp, window_days: int) -> list:
    """Ratios that gave a BUY within `window_days` before or after the signal week."""
    lo, hi = day - pd.Timedelta(days=window_days), day + pd.Timedelta(days=window_days)
    return [title for title, df in data.items()
            if ((df["Signal"] == "buy") & df["Date"].between(lo, hi)).any()]


# ----------------------------------------------------------------------------------------
# Forward returns and weights
# ----------------------------------------------------------------------------------------
def close_at(closes: pd.DataFrame, day: pd.Timestamp):
    """(week date, close) of the week containing the day, or of the last earlier week."""
    upto = closes[closes["Date"].dt.to_period("W") <= day.to_period("W")]
    if upto.empty:
        return None, np.nan
    return upto["Date"].iloc[-1], float(upto["Close"].iloc[-1])


def forward_returns(closes: dict, entry: pd.Timestamp, years: int) -> dict:
    """Return of each index from the signal week to `years` later.
    If that date is beyond the latest data, the return is measured to the latest week (complete=False)."""
    target = entry + pd.DateOffset(years=years)
    last = min(df["Date"].iloc[-1] for df in closes.values())
    complete = target.to_period("W") <= last.to_period("W")
    end = target if complete else last
    rets, e_date, x_date = {}, None, None
    for name, df in closes.items():
        e_date, e_px = close_at(df, entry)
        x_date, x_px = close_at(df, end)
        rets[name] = x_px / e_px - 1 if e_px and not np.isnan(e_px) and not np.isnan(x_px) else np.nan
    return {"rets": rets, "complete": complete, "entry": e_date, "exit": x_date}


def rank_weights(values: dict) -> dict:
    """Highest value gets the highest weight. 3 indices: 3:2:1 = 50% / 33% / 17%. Ties share the higher weight."""
    s = pd.Series(values, dtype=float)
    raw = len(s) - s.rank(ascending=False, method="min") + 1
    return (raw / raw.sum()).to_dict()


def rating_from_rank(values: dict) -> dict:
    s = pd.Series(values, dtype=float)
    hi, lo = s.max(), s.min()
    if hi == lo:
        return dict.fromkeys(values, "Moderate")
    return {k: "Overweight" if v == hi else "Underweight" if v == lo else "Moderate" for k, v in s.items()}


# ----------------------------------------------------------------------------------------
# One row per year
# ----------------------------------------------------------------------------------------
def build_rows(data: dict, closes: dict, start: pd.Timestamp, today: pd.Timestamp,
               window_days: int, min_signals: int, years: int) -> list:
    days = []
    n = 0
    while start + pd.DateOffset(years=n) <= today:
        days.append((f"{start + pd.DateOffset(years=n):%d/%m/%Y}", start + pd.DateOffset(years=n)))
        n += 1
    if days and (today - days[-1][1]).days > 7:          # also show where things stand now
        days.append((f"Latest ({today:%d/%m/%Y})", today))

    rows = []
    for label, day in days:
        signals = {title: signal_on(df, day) for title, df in data.items()}
        used = day
        if all(s == "avoid" for s in signals.values()):  # no BUY: take the nearest earlier one
            buy_day = last_buy(data, day)
            if buy_day is not None:
                used = buy_day
                signals = {title: signal_on(df, used) for title, df in data.items()}

        near = buys_near(data, used, window_days)
        fwd = forward_returns(closes, used, years)
        complete = all(signals.values())
        have_fwd = not any(np.isnan(v) for v in fwd["rets"].values())

        row = {"label": label, "day": day, "used": used, "signals": signals, "near": len(near),
               "fwd": fwd, "ok": complete, "method": None, "weights": None, "ratings": None}
        if complete:
            if len(near) >= min_signals and have_fwd:
                row["method"] = f"{years}Y forward" + ("" if fwd["complete"] else " (so far)")
                row["weights"] = rank_weights(fwd["rets"])
                row["ratings"] = rating_from_rank(fwd["rets"])
            else:
                score = scores(signals)
                row["method"] = "Signals"
                row["weights"] = rank_weights(score)
                row["ratings"] = rating_from_score(score)
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------------------
# Screen
# ----------------------------------------------------------------------------------------
def _style(v):
    if isinstance(v, str):
        for name, css in COLOURS.items():
            if v.startswith(name):
                return css
        if v == "BUY":
            return "background-color: #bbf7d0; color: #14532d"
    return ""


def render(oldest_first: bool = True) -> None:
    st.subheader("Signal Dashboard")

    with st.form("dashboard_form"):
        c1, c2, c3, c4 = st.columns(4)
        chosen = c1.date_input("Start date", value=date(2018, 4, 1), min_value=date(2008, 1, 1),
                               max_value=date.today(), format="DD/MM/YYYY")
        window_days = c2.number_input("Signals are 'near' within (days)", 0, 90, 30,
                                      help="BUY signals of different ratios this close to each other count as one group.")
        min_signals = c3.selectbox("Use forward returns when this many signals are near", [2, 3], index=1)
        years = c4.selectbox("Look forward", [1, 2], index=0, format_func=lambda y: f"{y} year" + ("s" if y > 1 else ""))
        st.form_submit_button("Update")

    data, closes = {}, {}
    try:
        for title, (*_, top, bottom) in RATIOS.items():
            df = build_ratio(top, bottom)
            df["Signal"] = make_signal(df, title)  # fixed rules in common.py
            data[title] = df
        for name, gid in INDEX_GID.items():
            closes[name] = load_index(gid)[["Date", "Close"]]
    except Exception as e:
        st.error(f"Could not load data: {e}")
        return

    rows = build_rows(data, closes, pd.Timestamp(chosen), pd.Timestamp(date.today()),
                      int(window_days), int(min_signals), int(years))
    if not rows:
        st.info("Pick a start date on or before today.")
        return

    # ---- headline: latest row that has data -------------------------------------------
    good = [r for r in rows if r["ok"]]
    if good:
        last = good[-1]
        st.caption(f"Latest: **{last['label']}** · signal week "
                   f"{last['used'] - pd.Timedelta(days=last['used'].weekday()):%d/%m/%Y} · basis: {last['method']}")
        cols = st.columns(3)
        for col, name in zip(cols, INDICES):
            col.metric(name, f"{last['weights'][name] * 100:.0f}%", last["ratings"][name], delta_color="off", border=True)
    used_fwd = sum(1 for r in good if str(r["method"]).startswith(f"{years}Y"))
    st.caption(f"{len(good)} periods · {used_fwd} used {years}-year forward returns "
               f"(≥ {min_signals} signals within {int(window_days)} days) · the rest used the signal rule. "
               f"Forward-return weights use hindsight, and rows marked *so far* can still change.")

    # ---- main table -------------------------------------------------------------------
    show = list(rows) if oldest_first else list(reversed(rows))
    table = []
    for r in show:
        sig = r["signals"]
        row = {"Date": r["label"],
               "Signal week": f"{r['used'] - pd.Timedelta(days=r['used'].weekday()):%d/%m/%Y}"}
        row.update({RATIOS[t][0]: (s or "no data").upper() for t, s in sig.items()})
        row["Signals near"] = f"{r['near']} of {len(RATIOS)}"
        row["Basis"] = r["method"] or "–"
        for name in INDICES:
            row[name] = f"{r['ratings'][name]} · {r['weights'][name] * 100:.0f}%" if r["ok"] else "No data"
        table.append(row)
    result = pd.DataFrame(table)
    st.dataframe(result.style.map(_style, subset=[RATIOS[t][0] for t in RATIOS] + INDICES),
                 hide_index=True, width="stretch")

    # ---- weights chart ----------------------------------------------------------------
    chart_rows = [{"Date": r["label"], "Index": name, "Weight": r["weights"][name]}
                  for r in show if r["ok"] for name in INDICES]
    if chart_rows:
        chart = alt.Chart(pd.DataFrame(chart_rows)).mark_bar().encode(
            x=alt.X("Date:N", sort=[r["label"] for r in show], title=None, axis=alt.Axis(labelAngle=-30)),
            y=alt.Y("Weight:Q", title="Weight", axis=alt.Axis(format="%"), stack="normalize"),
            color=alt.Color("Index:N", scale=alt.Scale(domain=INDICES, range=[INDEX_COLOUR[i] for i in INDICES]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Date:N", "Index:N", alt.Tooltip("Weight:Q", format=".0%")],
        ).properties(height=300)
        st.altair_chart(chart, width="stretch")

    # ---- forward returns behind the weights -------------------------------------------
    with st.expander(f"{years}-year forward return of each index from the signal week"):
        fr = []
        for r in show:
            f = r["fwd"]
            fr.append({"Date": r["label"],
                       "Window": (f"{f['entry']:%d/%m/%Y} → {f['exit']:%d/%m/%Y}" if f["entry"] is not None else "–"),
                       **{name: (f["rets"][name] * 100 if not np.isnan(f["rets"][name]) else None) for name in INDICES},
                       "Status": "Complete" if f["complete"] else "So far"})
        st.dataframe(pd.DataFrame(fr), hide_index=True, width="stretch",
                     column_config={name: st.column_config.NumberColumn(f"{name} %", format="%+.1f%%") for name in INDICES})


if __name__ == "__main__":
    st.set_page_config(page_title="Signal Dashboard", layout="wide")
    render()