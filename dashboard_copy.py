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
RANK_WEIGHTS = [40, 30, 20, 10]

# When two assets have the same score, the one listed first here ranks higher.
# Change the order if you prefer another asset to win ties.
TIE_ORDER = ["Nifty", "Midcap", "Smallcap", "Gold"]

# RECENCY: a signal is held (BUY stays BUY, SELL stays SELL) until the opposite signal
# appears. Its vote is multiplied by this weight, so a fresh signal counts most and an old
# one counts less. age_years = time since that signal first fired. Change this to tune.
def recency_weight(age_years: float) -> float:
    return 1.0 / (1.0 + age_years)      # new = 1.0, 1 year old = 0.5, 3 years old = 0.25


class Sig(str):
    """'buy' / 'sell' / 'avoid' text that also remembers how old the signal is."""
    age_years = 0.0


# Vote for the FIRST index of a ratio. The second index gets the opposite.
#   buy  -> first +1, second -1
#   sell -> first -1, second +1
#   avoid-> nobody gets a vote
POINTS = {"buy": 1, "avoid": 0, "sell": -1}

COLOURS = {"Overweight": "background-color: #bbf7d0; color: #14532d",
           "Moderate": "background-color: #fef08a; color: #713f12",
           "Underweight": "background-color: #fecaca; color: #7f1d1d"}
SIGNAL_COLOURS = {"BUY": "background-color: #bbf7d0; color: #14532d",
                  "SELL": "background-color: #fecaca; color: #7f1d1d"}


def scores(signals: dict) -> dict:
    """Add up the votes of all 6 ratios for every asset."""
    score = dict.fromkeys(INDICES, 0)
    for title, signal in signals.items():
        _, first, second = RATIOS[title][:3]
        point = POINTS[signal] * recency_weight(getattr(signal, "age_years", 0.0))
        score[first] += point
        score[second] -= point
    return score


def rank_weights(score: dict) -> dict:
    """Rank assets by score and give RANK_WEIGHTS (40/30/20/10) in that order.
    Assets with the same score are ranked by TIE_ORDER, so the weights are always
    exactly 40 / 30 / 20 / 10. Returns numbers in %."""
    order = sorted(INDICES, key=lambda name: (-round(score[name], 9), TIE_ORDER.index(name)))
    return {name: RANK_WEIGHTS[place] for place, name in enumerate(order)}


def weights(signals: dict) -> dict:
    """Label + weight % text for the table."""
    pct = rank_weights(scores(signals))
    equal = 100 / len(INDICES)
    out = {}
    for name in INDICES:
        w = pct[name]
        label = "Overweight" if w > equal else "Underweight" if w < equal else "Moderate"
        out[name] = f"{label} · {round(w, 1):g}%"
    return out


def colour(value) -> str:
    return next((css for key, css in COLOURS.items() if str(value).startswith(key)), "")


def signal_colour(value) -> str:
    return SIGNAL_COLOURS.get(value, "")


def _week(df: pd.DataFrame) -> pd.Series:
    """Week of every row. build_signal_data() stores it once, so lookups stay fast."""
    return df["Week"] if "Week" in df else df["Date"].dt.to_period("W")


def signal_on(df: pd.DataFrame, day: pd.Timestamp):
    """Held signal for the week containing the day (BUY/SELL carried forward until the
    opposite signal), with its age. None if that data is missing."""
    upto = df[_week(df) <= day.to_period("W")]
    if upto.empty or (day - upto["Date"].iloc[-1]).days > 10:
        return None
    sig = Sig(upto["Held"].iloc[-1])
    since = upto["Since"].iloc[-1]
    if sig != "avoid" and pd.notna(since):
        sig.age_years = max((day - since).days, 0) / 365.25
    return sig


def last_active(data: dict, day: pd.Timestamp):
    """Latest week, on or before the day, where any ratio gave BUY or SELL. None if never."""
    found = []
    for df in data.values():
        active = df[(df["Signal"] != "avoid") & (_week(df) <= day.to_period("W"))]
        if not active.empty:
            found.append(active["Date"].iloc[-1])
    return max(found) if found else None


def build_signal_data() -> dict:
    """Ratio table with a Signal column for each of the 6 ratios (fixed rules in common.py)."""
    data = {}
    for title, (*_, top, bottom) in RATIOS.items():
        df = build_ratio(top, bottom, BUY_RULES[title].get("scale", 100))
        df["Signal"] = make_signal(df, title)
        # carry the last BUY/SELL forward until the opposite one; remember when it started
        raw = df["Signal"].where(df["Signal"] != "avoid")
        flip = raw.ffill() != raw.ffill().shift()
        df["Held"] = raw.ffill().fillna("avoid")
        df["Since"] = df["Date"].where(raw.notna() & flip).ffill()
        df["Week"] = df["Date"].dt.to_period("W")
        data[title] = df
    return data


def signals_for(data: dict, day: pd.Timestamp):
    """The 6 held signals for a date (each BUY/SELL carried forward until the opposite
    signal), and the date they come from."""
    return {title: signal_on(df, day) for title, df in data.items()}, day


def render(oldest_first: bool = True) -> None:
    st.title("Signal Dashboard")
    st.caption("Each ratio votes: BUY = first index up, second down. SELL = first index down, "
               "second up. A signal stays in force until the opposite one appears, and newer signals "
               "carry more weight than older ones. AVOID = no signal yet. Assets are ranked by total votes and get "
               + " / ".join(f"{w}%" for w in RANK_WEIGHTS)
               + ". Equal scores are ranked by TIE_ORDER: " + ", ".join(TIE_ORDER) + ".")

    with st.form("pick_copy"):
        chosen = st.date_input("Date", value=date(2018, 4, 1), min_value=date(2008, 1, 1),
                               max_value=date.today(), format="DD/MM/YYYY")
        submitted = st.form_submit_button("Submit")

    if not submitted:
        return

    try:
        data = build_signal_data()
    except Exception as e:
        st.error(f"Could not load data: {e}")
        return

    table = []
    start = pd.Timestamp(chosen)
    for n in range(date.today().year - chosen.year + 1):
        day = start + pd.DateOffset(years=n)            # same date, one year later each time
        if day.date() > date.today():
            break

        signals, used = signals_for(data, day)

        row = {"Date": f"{day:%d/%m/%Y}",
               "Signal week": f"{used - pd.Timedelta(days=used.weekday()):%d/%m/%Y}"}
        row.update({RATIOS[t][0]: (s or "no data").upper() for t, s in signals.items()})
        complete = all(signals.values())
        row.update(weights(signals) if complete else dict.fromkeys(INDICES, "No data"))
        table.append(row)

    result = pd.DataFrame(table)
    if not oldest_first:
        result = result.iloc[::-1].reset_index(drop=True)
    st.dataframe(
        result.style.map(colour, subset=INDICES).map(signal_colour, subset=SIGNAL_COLS),
        hide_index=True, use_container_width=True,
    )


if __name__ == "__main__":
    st.set_page_config(page_title="Signal Dashboard", layout="wide")
    render()