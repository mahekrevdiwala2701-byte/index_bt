"""Signal Dashboard: 4 assets (Nifty, Midcap, Smallcap, Gold) and 6 ratios.
Run with: streamlit run dashboard.py   (or as a tab from app.py)"""

from datetime import date

import pandas as pd
import streamlit as st

from common import (BUY_RULES, GOLD_GID, LARGECAP_GID, MIDCAP_GID, SMALLCAP_GID,
                    build_ratio, make_signal)

# ratio name in common.py: (table heading, first index, second index, gids)
RATIOS = {
    "Midcap 100 / Smallcap 100": ("Midcap/Smallcap", "Midcap", "Smallcap", MIDCAP_GID, SMALLCAP_GID),
    "Nifty 100 / Nifty Midcap 100": ("Nifty/Midcap", "Nifty", "Midcap", LARGECAP_GID, MIDCAP_GID),
    "Nifty100 / Nifty Smallcap100": ("Nifty/Smallcap", "Nifty", "Smallcap", LARGECAP_GID, SMALLCAP_GID),
    # Gold is the SECOND index in these three, so a BUY here votes Nifty/Midcap/Smallcap up
    # and Gold down; a SELL votes Gold up and the equity index down.
    "Nifty 100 / Gold": ("Nifty/Gold", "Nifty", "Gold", LARGECAP_GID, GOLD_GID),
    "Midcap 100 / Gold": ("Midcap/Gold", "Midcap", "Gold", MIDCAP_GID, GOLD_GID),
    "Smallcap 100 / Gold": ("Smallcap/Gold", "Smallcap", "Gold", SMALLCAP_GID, GOLD_GID),
}
INDICES = ["Nifty", "Midcap", "Smallcap", "Gold"]
SIGNAL_COLS = [v[0] for v in RATIOS.values()]

# Weight for 1st, 2nd, 3rd, 4th best asset. Must have one number per asset.
# A 0 means that rank is left out: with 50/30/20/0 all 4 assets are ranked every week, the
# lowest one gets nothing and the top 3 get 50 / 30 / 20. Next week all 4 are ranked again,
# so a left-out asset comes back as soon as it is no longer last.
# 65/35/0/0 works the same way, but only the top 2 are held and the lowest 2 are left out.
WEIGHT_SCHEMES = {
    "50 / 30 / 20 (leave out the lowest)": (50, 30, 20, 0),
    "40 / 30 / 20 / 10": (40, 30, 20, 10),
    "65 / 35 (top 2 only)": (65, 35, 0, 0),
}
RANK_WEIGHTS = next(iter(WEIGHT_SCHEMES.values()))     # default = first scheme above


def scheme_text(rank_w=RANK_WEIGHTS) -> str:
    """'50% / 30% / 20%, lowest left out', '65% / 35%, lowest 2 left out' or '40% / 30% / 20% / 10%'."""
    kept = " / ".join(f"{w}%" for w in rank_w if w)
    out = rank_w.count(0)
    return kept + (", lowest left out" if out == 1 else f", lowest {out} left out" if out else "")

# When two assets have the same score, the one listed first here ranks higher.
# Change the order if you prefer another asset to win ties.
TIE_ORDER = ["Nifty", "Midcap", "Smallcap", "Gold"]

# Only BUY and SELL count. AVOID weeks are ignored: each ratio keeps its last BUY or SELL
# until the opposite signal appears ("held" signal).
# Vote for the FIRST index of a ratio. The second index gets the opposite.
#   buy  -> first +1, second -1
#   sell -> first -1, second +1
#   none -> the ratio has not given any BUY or SELL yet (start of the data), no vote
POINTS = {"buy": 1, "sell": -1, "none": 0}


def label(signal) -> str:
    """Text shown in the tables: BUY, SELL, — (no BUY/SELL yet) or NO DATA."""
    if signal is None:
        return "NO DATA"
    return "—" if signal == "none" else signal.upper()

COLOURS = {"Overweight": "background-color: #bbf7d0; color: #14532d",
           "Moderate": "background-color: #fef08a; color: #713f12",
           "Underweight": "background-color: #fecaca; color: #7f1d1d",
           "Excluded": "background-color: #e2e8f0; color: #475569"}
SIGNAL_COLOURS = {"BUY": "background-color: #bbf7d0; color: #14532d",
                  "SELL": "background-color: #fecaca; color: #7f1d1d"}


def scores(signals: dict) -> dict:
    """Add up the votes of all 6 ratios for every asset."""
    score = dict.fromkeys(INDICES, 0)
    for title, signal in signals.items():
        _, first, second = RATIOS[title][:3]
        point = POINTS[signal]
        score[first] += point
        score[second] -= point
    return score


def rank_weights(score: dict, rank_w=RANK_WEIGHTS) -> dict:
    """Rank assets by score and give rank_w (e.g. 50/30/20/0) in that order.
    Assets with the same score are ranked by TIE_ORDER, so the weights always add up to
    exactly 100. Returns numbers in %."""
    order = sorted(INDICES, key=lambda name: (-score[name], TIE_ORDER.index(name)))
    return {name: rank_w[place] for place, name in enumerate(order)}


def weights(signals: dict, rank_w=RANK_WEIGHTS) -> dict:
    """Label + weight % text for the table."""
    pct = rank_weights(scores(signals), rank_w)
    equal = 100 / len(INDICES)
    out = {}
    for name in INDICES:
        w = pct[name]
        label = ("Excluded" if w == 0 else "Overweight" if w > equal
                 else "Underweight" if w < equal else "Moderate")
        out[name] = f"{label} · {round(w, 1):g}%"
    return out


def colour(value) -> str:
    return next((css for key, css in COLOURS.items() if str(value).startswith(key)), "")


def signal_colour(value) -> str:
    return SIGNAL_COLOURS.get(value, "")


def _next_week(day: pd.Timestamp) -> pd.Timestamp:
    """Monday 00:00 after the week (Mon-Sun) that contains the day."""
    return day.to_period("W").start_time + pd.Timedelta(days=7)


def signal_on(df: pd.DataFrame, day: pd.Timestamp, next_week: pd.Timestamp = None):
    """Held signal (last BUY or SELL) for the week containing the day, or None if that data
    is missing. df is sorted by Date, so a binary search finds the row fast."""
    n = int(df["Date"].searchsorted(_next_week(day) if next_week is None else next_week, side="left"))
    if n == 0 or (day - df["Date"].iloc[n - 1]).days > 10:
        return None
    return df["Held"].iloc[n - 1]


def build_signal_data() -> dict:
    """Ratio table with a Signal column for each of the 6 ratios (fixed rules in common.py)."""
    data = {}
    for title, (*_, top, bottom) in RATIOS.items():
        df = build_ratio(top, bottom, BUY_RULES[title].get("scale", 100))
        df["Signal"] = make_signal(df, title)
        # drop AVOID: carry the last BUY / SELL forward until the opposite one appears
        held = df["Signal"].where(df["Signal"] != "avoid").ffill()
        df["Held"] = held.fillna("none")
        df["Week"] = df["Date"].dt.to_period("W")
        data[title] = df
    return data


def signals_for(data: dict, day: pd.Timestamp):
    """The 6 held signals (BUY or SELL only) for a date, and the date they are for."""
    after = _next_week(day)
    return {title: signal_on(df, day, after) for title, df in data.items()}, day


def changed_signals(old: dict, new: dict) -> list:
    """Ratios whose signal is different this week, e.g. ['Nifty/Gold: BUY→SELL']."""
    if old is None:
        return []
    return [f"{RATIOS[t][0]}: {label(old[t])}→{label(new[t])}"
            for t in new if old.get(t) != new[t]]


def weekly_signals(data: dict, start: pd.Timestamp, end: pd.Timestamp = None,
                   rank_w=RANK_WEIGHTS) -> pd.DataFrame:
    """One row per week from the start week to the latest week with data.

    Every week the 6 signals are checked. If ANY of them is different from the week before,
    that week is a rebalance week and the weights are worked out again. If nothing changed,
    the weights of the last rebalance are kept. The first week with all 6 signals is the
    first purchase (START).
    Columns: Week, 6 signals, Changed, Rebalance, 4 weights, plus _changed
    (set of changed ratio headings, used for colouring)."""
    last = max(df["Date"].iloc[-1] for df in data.values())
    end = min(end, last) if end is not None else last
    rows, prev, held = [], None, None
    for week in pd.period_range(start.to_period("W"), end.to_period("W"), freq="W"):
        day = min(week.start_time + pd.Timedelta(days=6), end)
        signals, _ = signals_for(data, day)
        row = {"Week": week.start_time}
        row.update({RATIOS[t][0]: label(s) for t, s in signals.items()})
        if not all(signals.values()):           # some ratio has no data this week
            row.update({"Changed": "", "Rebalance": "", "_changed": set()})
            row.update(dict.fromkeys(INDICES, "No data"))
            rows.append(row)
            continue
        changes = changed_signals(prev, signals)
        if prev is None:
            action = "START"
        elif changes:
            action = "YES"
        else:
            action = ""
        if action:                              # rebalance: new weights from this week's signals
            held = weights(signals, rank_w)
        row.update({"Changed": ", ".join(changes), "Rebalance": action,
                    "_changed": {c.split(":")[0] for c in changes}})
        row.update(held)
        rows.append(row)
        prev = signals
    return pd.DataFrame(rows)


@st.cache_data(ttl=300, show_spinner=False)
def cached_weekly_signals(start: pd.Timestamp, end: pd.Timestamp, rank_w: tuple) -> pd.DataFrame:
    """weekly_signals() for the dashboard, kept for 5 minutes so reruns are instant."""
    return weekly_signals(build_signal_data(), start, end, rank_w)


def render(oldest_first: bool = True) -> None:
    st.title("Signal Dashboard")
    st.caption("Each ratio votes: BUY = first index up, second down. SELL = first index down, "
               "second up. Only BUY and SELL count: AVOID weeks are ignored and each ratio keeps its "
               "last BUY or SELL until the opposite signal appears. Assets are ranked by total votes and "
               "get the weights you pick below (default " + scheme_text() + "; the lowest-ranked "
               "asset is checked again every week)"
               + ". Equal scores are ranked by TIE_ORDER: " + ", ".join(TIE_ORDER) + ". "
               "The signals are checked every week; if any of them flips (BUY↔SELL), the portfolio "
               "is rebalanced that week.")

    with st.form("pick"):
        c1, c2, c4, c3 = st.columns([1, 1, 1.4, 1.2])
        chosen = c1.date_input("From date", value=date(2018, 4, 1), min_value=date(2008, 1, 1),
                               max_value=date.today(), format="DD/MM/YYYY")
        until = c2.date_input("End date", value=date.today(), min_value=date(2008, 1, 1),
                              max_value=date.today(), format="DD/MM/YYYY",
                              help="Last week to show. Defaults to the latest week.")
        scheme = c4.selectbox("Weights", list(WEIGHT_SCHEMES), index=0,
                              help="Weight for the 1st, 2nd, 3rd and 4th ranked asset. "
                                   "65 / 35 holds only the top 2.")
        only_rebal = c3.checkbox("Show only rebalance weeks", value=False,
                                 help="Hide weeks where none of the 6 signals changed.")
        submitted = st.form_submit_button("Submit")

    # remember the last submit, so the table stays on screen when anything else on the
    # page (another tab, the date-order switch) makes Streamlit rerun the script
    if submitted:
        st.session_state["dash_pick"] = (chosen, until, scheme, only_rebal)
    if "dash_pick" not in st.session_state:
        st.info("Pick a date and press Submit to see the signals for every week.")
        return
    chosen, until, scheme, only_rebal = st.session_state["dash_pick"]
    if until < chosen:
        st.warning("End date must be on or after the From date.")
        return

    try:
        with st.spinner("Loading signals and checking every week..."):
            result = cached_weekly_signals(pd.Timestamp(chosen), pd.Timestamp(until),
                                           WEIGHT_SCHEMES[scheme])
    except Exception as e:
        st.error(f"Could not build the weekly table: {type(e).__name__}: {e}")
        return
    if result.empty:
        st.warning("No weeks with data from this date.")
        return

    n_rebal = int((result["Rebalance"] == "YES").sum())
    st.caption(f"Signals checked every week: {len(result)} weeks, "
               f"{n_rebal} rebalances (a week where at least one of the 6 signals flipped). "
               "Weeks with no change keep the weights of the last rebalance. "
               "Changed signals have a thick border.")

    result = result.copy()
    if only_rebal:
        result = result[result["Rebalance"] != ""]
    if not oldest_first:
        result = result.iloc[::-1]
    result = result.reset_index(drop=True)

    changed = result.pop("_changed")

    def mark_changes(frame: pd.DataFrame) -> pd.DataFrame:
        css = pd.DataFrame("", index=frame.index, columns=frame.columns)
        for i, cols in changed.items():
            for c in cols:
                css.loc[i, c] = "border: 2px solid #1e293b; font-weight: 700"
        css.loc[frame["Rebalance"] != "", "Rebalance"] = \
            "background-color: #dbeafe; color: #1e3a8a; font-weight: 700"
        return css

    st.dataframe(
        result.style.map(colour, subset=INDICES).map(signal_colour, subset=SIGNAL_COLS)
        .apply(mark_changes, axis=None),
        hide_index=True, use_container_width=True, height=600,
        column_config={"Week": st.column_config.DateColumn("Week of", format="DD/MM/YYYY")},
    )


if __name__ == "__main__":
    st.set_page_config(page_title="Signal Dashboard", layout="wide")
    render()