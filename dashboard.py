"""Run with: streamlit run dashboard.py"""
from datetime import date

import pandas as pd
import streamlit as st

from common import LARGECAP_GID, MIDCAP_GID, SMALLCAP_GID, build_ratio, make_signal

# ratio name in common.py: (table heading, first index, second index, gids)
RATIOS = {
    "Midcap 100 / Smallcap 100": ("Midcap/Smallcap", "Midcap", "Smallcap", MIDCAP_GID, SMALLCAP_GID),
    "Nifty 100 / Nifty Midcap 100": ("Nifty/Midcap", "Nifty", "Midcap", LARGECAP_GID, MIDCAP_GID),
    "Nifty100 / Nifty Smallcap100": ("Nifty/Smallcap", "Nifty", "Smallcap", LARGECAP_GID, SMALLCAP_GID),
}
INDICES = ["Nifty", "Midcap", "Smallcap"]
COLOURS = {"Overweight": "background-color: #bbf7d0; color: #14532d",
           "Moderate": "background-color: #fef08a; color: #713f12",
           "Underweight": "background-color: #fecaca; color: #7f1d1d"}


def weights(signals: dict) -> dict:
    """BUY: first index +1, second -1. AVOID: the reverse. Then add up."""
    score = dict.fromkeys(INDICES, 0)
    for title, signal in signals.items():
        _, first, second = RATIOS[title][:3]
        point = 1 if signal == "buy" else -1
        score[first] += point
        score[second] -= point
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


st.set_page_config(page_title="Signal Dashboard", layout="wide")
st.title("Signal Dashboard")

with st.form("pick"):
    chosen = st.date_input("Date", value=date(2018, 4, 1), min_value=date(2008, 1, 1),
                           max_value=date.today(), format="DD/MM/YYYY")
    submitted = st.form_submit_button("Submit")

if submitted:
    data = {}
    try:
        for title, (*_, top, bottom) in RATIOS.items():
            df = build_ratio(top, bottom)
            df["Signal"] = make_signal(df, title)  # fixed rules in common.py
            data[title] = df
    except Exception as e:
        st.error(f"Could not load data: {e}")
        st.stop()

    table = []
    start = pd.Timestamp(chosen)
    for n in range(date.today().year - chosen.year + 1):
        day = start + pd.DateOffset(years=n)  # same date, one year later each time
        if day.date() > date.today():
            break
        signals = {title: signal_on(df, day) for title, df in data.items()}
        used = day
        if all(s == "avoid" for s in signals.values()):  # no BUY: take the nearest earlier one
            buy_day = last_buy(data, day)
            if buy_day is not None:
                used = buy_day
                signals = {title: signal_on(df, used) for title, df in data.items()}
        row = {"Date": f"{day:%d/%m/%Y}",
               "Signal week": f"{used - pd.Timedelta(days=used.weekday()):%d/%m/%Y}"}
        row.update({RATIOS[t][0]: (s or "no data").upper() for t, s in signals.items()})
        complete = all(signals.values())
        row.update(weights(signals) if complete else dict.fromkeys(INDICES, "No data"))
        table.append(row)

    result = pd.DataFrame(table)
    st.dataframe(result.style.map(lambda v: COLOURS.get(v, ""), subset=INDICES),
                 hide_index=True, use_container_width=True)