"""Shared helpers used by every tab."""
import io
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

SHEET_ID = "136p8k3fp8-sU5C0uBm5lVWXLpT_WUKor7vl7hEtEQ3k"

# Gold lives in a different Google Sheet (written by the Apps Script)
GOLD_SHEET_ID = "1kiOxwDzxY5NnyuwRkWi1MPvJcJvF2lIw9Rngyw4FkR0"

# LargeCap: Google Sheet. MidCap and SmallCap: only the p1.py CSVs
LARGECAP_GID = 981681976   # LargeCap_Weekly tab
GOLD_GID = 639715564       # GOLDBEES_Weekly tab (in GOLD_SHEET_ID)
MIDCAP_GID = "midcap100"
SMALLCAP_GID = "smallcap100"

# which spreadsheet each Google Sheet tab belongs to
SHEET_IDS = {
    LARGECAP_GID: SHEET_ID,
    GOLD_GID: GOLD_SHEET_ID,
}

DATA_DIR = Path(__file__).resolve().parent / "data"
CSV_FILES = {
    MIDCAP_GID: DATA_DIR / "nifty_midcap100_weekly.csv",
    SMALLCAP_GID: DATA_DIR / "nifty_smallcap100_weekly.csv",
}

# Fixed rules.
#   BUY  when RSI < rsi       and (Ratio - Lower channel) < diff
#   SELL when RSI > sell_rsi  and (Upper channel - Ratio) < sell_diff
#   otherwise AVOID (also AVOID if BUY and SELL are true in the same week)
# "scale" multiplies the ratio (default 100). Gold pairs need a bigger scale,
# because GOLDBEES (~100) divided by an index (~20,000+) is a tiny number.
# Fixed rules.
#   BUY  when RSI < rsi       and (Ratio - Lower channel) < diff
#   SELL when RSI > sell_rsi  and (Upper channel - Ratio) < sell_diff
#   otherwise AVOID (also AVOID if BUY and SELL are true in the same week)
# "scale" multiplies the ratio (default 100). The diff thresholds are in ratio units, so the
# ratio should sit around the same size (roughly 20-80) for every pair.
# GOLDBEES (~100) against an index (~20,000+) needs a scale of 10000 one way round
# (Gold / Index) and a scale of 0.1 the other way round (Index / Gold).
BUY_RULES = {
    "Midcap 100 / Smallcap 100": {"rsi": 50, "diff": 5, "sell_rsi": 60, "sell_diff": 5},
    "Nifty 100 / Nifty Midcap 100": {"rsi": 45, "diff": 2, "sell_rsi": 60, "sell_diff": 2},
    "Nifty100 / Nifty Smallcap100": {"rsi": 43, "diff": 2, "sell_rsi": 60, "sell_diff": 2},
    # Index / Gold pairs: starting values only. Tune after looking at the signals.
    "Nifty 100 / Gold": {"rsi": 45, "diff": 2, "sell_rsi": 60, "sell_diff": 2, "scale": 0.1},
    "Midcap 100 / Gold": {"rsi": 45, "diff": 2, "sell_rsi": 60, "sell_diff": 2, "scale": 0.1},
    "Smallcap 100 / Gold": {"rsi": 45, "diff": 2, "sell_rsi": 60, "sell_diff": 2, "scale": 0.1},
}
WEEKS_1Y = 52          # 1 year of weekly rows

NAMES = {
    LARGECAP_GID: "LargeCap",
    MIDCAP_GID: "MidCap",
    SMALLCAP_GID: "SmallCap",
    GOLD_GID: "Gold",
}

RSI_PERIOD = 21  # weeks
MA_PERIOD = 21   # weeks

# channel width = regression line +/- this many standard deviations
CHANNEL_WIDTH = 1.5        # all dashboards


def to_number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False), errors="coerce")


@st.cache_data(ttl=300)
def load_sheet(gid: int) -> pd.DataFrame:
    """Date, Close, RSI (21) from one live Google Sheet tab.

    If the tab has no RSI column (the Gold tab has only Date and Close),
    RSI is calculated here.
    """
    sheet_id = SHEET_IDS.get(gid, SHEET_ID)
    url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export"
    r = requests.get(url, params={"format": "csv", "gid": gid}, timeout=30)
    r.raise_for_status()

    empty = ValueError(f"the {NAMES[gid]} weekly tab in the Google Sheet has no data")
    try:
        df = pd.read_csv(io.StringIO(r.content.decode("utf-8")), dtype=str)
    except pd.errors.EmptyDataError:
        raise empty from None
    if df.shape[1] < 2:
        raise empty

    has_rsi = df.shape[1] >= 3
    df = df.iloc[:, :3] if has_rsi else df.iloc[:, :2]
    df.columns = ["Date", "Close", "RSI (21)"] if has_rsi else ["Date", "Close"]
    dates = df["Date"].astype(str).str.strip().str.replace("-", "/", regex=False)
    df["Date"] = pd.to_datetime(dates, format="%d/%m/%Y", errors="coerce")
    df["Close"] = to_number(df["Close"])
    if has_rsi:
        df["RSI (21)"] = to_number(df["RSI (21)"])
    else:
        df = df.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)
        df["RSI (21)"] = calc_rsi(df["Close"])
    return df


@st.cache_data(ttl=300)
def load_csv(gid: str) -> pd.DataFrame:
    """Date, Close, RSI (21) from one weekly CSV. RSI is calculated here."""
    path = CSV_FILES[gid]
    if not path.exists():
        raise ValueError(f"{path} not found. Run p1.py first")
    raw = pd.read_csv(path)
    raw.columns = raw.columns.str.strip().str.lower()
    # accepts 2023-05-02 (from p1.py) and 02-05-2023 or 02/05/2023 (re-saved by Excel)
    text = raw["date"].astype(str).str.strip().str.replace("/", "-", regex=False)
    dates = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    dates = dates.fillna(pd.to_datetime(text, format="%d-%m-%Y", errors="coerce"))
    df = pd.DataFrame({"Date": dates, "Close": to_number(raw["close"])})
    df = df.dropna().sort_values("Date").reset_index(drop=True)
    if len(df) < 2:
        raise ValueError(f"{path.name}: {len(raw)} rows, {len(df)} usable. "
                         f"First rows: {raw.head(3).to_dict('records')}")
    df["RSI (21)"] = calc_rsi(df["Close"])
    return df


def load_index(gid) -> pd.DataFrame:
    """Date, Close, RSI (21) for one index, oldest first."""
    df = load_csv(gid) if gid in CSV_FILES else load_sheet(gid)
    df = df.dropna(subset=["Date", "Close"]).drop_duplicates("Date", keep="last")
    if len(df) < 2:
        raise ValueError(f"no data for {NAMES[gid]}")
    return df.sort_values("Date").reset_index(drop=True)


def calc_rsi(close: pd.Series, period: int = RSI_PERIOD) -> np.ndarray:
    """Wilder RSI, the same method as the RSI (21) column in the weekly tabs."""
    rsi = np.full(len(close), np.nan)
    if len(close) <= period:
        return rsi
    change = close.diff().to_numpy()
    gain = np.where(change > 0, change, 0.0)
    loss = np.where(change < 0, -change, 0.0)
    avg_gain = gain[1 : period + 1].mean()
    avg_loss = loss[1 : period + 1].mean()
    for i in range(period, len(close)):
        if i > period:
            avg_gain = (avg_gain * (period - 1) + gain[i]) / period
            avg_loss = (avg_loss * (period - 1) + loss[i]) / period
        rsi[i] = 100.0 if avg_loss == 0 else 100 - 100 / (1 + avg_gain / avg_loss)
    return rsi


def fit_line(y: pd.Series):
    """Same as =SLOPE() and =INTERCEPT() with x = 1, 2, 3, ..."""
    x = np.arange(1, len(y) + 1)
    slope, intercept = np.polyfit(x, y.to_numpy(dtype=float), 1)
    return x, float(slope), float(intercept)


def make_signal(df: pd.DataFrame, title: str) -> np.ndarray:
    """'buy', 'sell' or 'avoid' for every week."""
    rule = BUY_RULES[title]
    buy = (df["RSI"] < rule["rsi"]) & (df["Ratio - Lower channel"] < rule["diff"])
    sell = (df["RSI"] > rule["sell_rsi"]) & (df["Upper channel - Ratio"] < rule["sell_diff"])
    return np.select([buy & ~sell, sell & ~buy], ["buy", "sell"], default="avoid")

def show_chart(df: pd.DataFrame, title: str) -> None:
    """Ratio with regression line and channel. Green triangles up = buy, red triangles down = sell."""
    names = ["Ratio", "Regression line", "Upper channel", "Lower channel"]
    lines = df.melt("Date", names, var_name="Line", value_name="Value")
    y_axis = alt.Y("Value:Q", title=title, scale=alt.Scale(zero=False))

    line_chart = alt.Chart(lines).mark_line().encode(
        x=alt.X("Date:T", title=None),
        y=y_axis,
        color=alt.Color("Line:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=names,
                                        range=["#3b82f6", "#ef4444", "#9ca3af", "#9ca3af"])),
    )
    buys = df[df["Signal"] == "buy"].rename(columns={"Ratio": "Value"})
    buy_markers = alt.Chart(buys).mark_point(
        shape="triangle-up", size=90, filled=True, color="#16a34a", opacity=1
    ).encode(
        x="Date:T",
        y=y_axis,
        tooltip=[alt.Tooltip("Date:T", title="Buy week", format="%d/%m/%Y"),
                 alt.Tooltip("Value:Q", title="Ratio", format=".2f"),
                 alt.Tooltip("RSI:Q", format=".2f"),
                 alt.Tooltip("Ratio - Lower channel:Q", title="Diff", format=".2f")],
    )
    sells = df[df["Signal"] == "sell"].rename(columns={"Ratio": "Value"})
    sell_markers = alt.Chart(sells).mark_point(
        shape="triangle-down", size=90, filled=True, color="#dc2626", opacity=1
    ).encode(
        x="Date:T",
        y=y_axis,
        tooltip=[alt.Tooltip("Date:T", title="Sell week", format="%d/%m/%Y"),
                 alt.Tooltip("Value:Q", title="Ratio", format=".2f"),
                 alt.Tooltip("RSI:Q", format=".2f"),
                 alt.Tooltip("Upper channel - Ratio:Q", title="Diff", format=".2f")],
    )
    st.altair_chart((line_chart + buy_markers + sell_markers).properties(height=450).interactive(),
                    use_container_width=True)

def build_ratio(top_gid, bottom_gid, scale: float = 100) -> pd.DataFrame:
    """Ratio = top close / bottom close * scale, matched week by week."""
    top = load_index(top_gid)[["Date", "Close"]]
    bottom = load_index(bottom_gid)[["Date", "Close"]]
    # match by week, as the sheet and the CSVs may date the same week differently
    top = top.assign(Week=top["Date"].dt.to_period("W")).drop_duplicates("Week", keep="last")
    bottom = bottom.assign(Week=bottom["Date"].dt.to_period("W")).drop_duplicates("Week", keep="last")
    both = top.merge(bottom.drop(columns="Date"), on="Week", suffixes=("_top", "_bottom"))
    both = both.sort_values("Date")
    if len(both) < 2:
        raise ValueError("the two indices have no weeks in common")

    df = pd.DataFrame({"Date": both["Date"],
                       "Ratio": both["Close_top"] / both["Close_bottom"] * scale})
    df = df.reset_index(drop=True)
    df["RSI"] = calc_rsi(df["Ratio"])
    df["Moving average"] = df["RSI"].rolling(MA_PERIOD).mean()   # average of RSI

    x, slope, intercept = fit_line(df["Ratio"])
    df["c(x)"] = x
    df["Slope"] = slope                                    # =SLOPE(B:B, E:E)
    df["Intercept"] = intercept                            # =INTERCEPT(B:B, E:E)
    df["Regression line"] = intercept + slope * x          # =$H$2+($G$2*E2)
    df["Residual"] = df["Ratio"] - df["Regression line"]   # =B2-I2
    sd = float(df["Residual"].std(ddof=0))                 # =STDEV.P(J:J)
    df["Residual SD"] = sd                                 # =$K$2
    df["Upper channel"] = df["Regression line"] + CHANNEL_WIDTH * sd
    df["Lower channel"] = df["Regression line"] - CHANNEL_WIDTH * sd
    df["Ratio - Lower channel"] = df["Ratio"] - df["Lower channel"]   # used by BUY
    df["Upper channel - Ratio"] = df["Upper channel"] - df["Ratio"]   # used by SELL
    # 1-year returns on the ratio, in %
    df["1Y forward ret %"] = (df["Ratio"].shift(-WEEKS_1Y) / df["Ratio"] - 1) * 100
    df["2Y forward ret %"] = (df["Ratio"].shift(-2 * WEEKS_1Y) / df["Ratio"] - 1) * 100
    return df
# Calculated for every ratio (the signals need them) but not shown on screen.
HIDDEN_COLS = ["c(x)", "Slope", "Intercept", "Regression line", "Residual", "Residual SD",
               "Upper channel", "Lower channel", "Ratio - Lower channel", "Upper channel - Ratio"]
SHOWN_COLS = ["Date", "Ratio", "RSI", "Moving average", "Signal",
              "1Y forward ret %", "2Y forward ret %"]

def show_ratio_tab(title: str, top_gid, bottom_gid, oldest_first: bool) -> None:
    st.subheader(title)
    try:
        scale = BUY_RULES[title].get("scale", 100)
        df = build_ratio(top_gid, bottom_gid, scale)
    except Exception as e:
        st.error(f"Could not load {title}: {e}")
        return

    st.caption(f"Fitted on {len(df)} weeks, {df['Date'].min():%d/%m/%Y} to "
               f"{df['Date'].max():%d/%m/%Y}  |  Slope {df['Slope'].iloc[0]:.10f}  |  "
               f"Intercept {df['Intercept'].iloc[0]:.7f}")
    df["Signal"] = make_signal(df, title)
    latest = df.iloc[-1]
    st.markdown(f"**Latest signal: {latest['Signal'].upper()}** ({latest['Date']:%d/%m/%Y})")
    rule = BUY_RULES[title]
    st.caption(f"Buy when RSI < {rule['rsi']} and Ratio - Lower channel < {rule['diff']}. "
               f"Sell when RSI > {rule['sell_rsi']} and Upper channel - Ratio < {rule['sell_diff']}. "
               f"Green triangle up = buy week, red triangle down = sell week.")
    show_chart(df, title)

    num = st.column_config.NumberColumn
    st.dataframe(
        df.sort_values("Date", ascending=oldest_first),
        use_container_width=True,
        height=700,
        hide_index=True,
        column_config={
            "Date": st.column_config.DateColumn(format="DD/MM/YYYY"),
            "Ratio": num(title, format="%.4f"),
            "RSI": num(format="%.2f"),
            "Moving average": num(format="%.2f"),
            "Slope": num(format="%.10f"),
            "Intercept": num(format="%.9f"),
            "Regression line": num(format="%.9f"),
            "Residual": num(format="%.4f"),
            "Residual SD": num(format="%.4f"),
            "Upper channel": num(format="%.9f"),
            "Lower channel": num(format="%.9f"),
            "Ratio - Lower channel": num(f"{title} - Lower channel", format="%.4f"),
            "Upper channel - Ratio": num(f"Upper channel - {title}", format="%.4f"),
            "1Y forward ret %": num(format="%.2f%%"),
            "2Y forward ret %": num(format="%.2f%%"),
        },
    )
    st.subheader(title)
    try:
        scale = BUY_RULES[title].get("scale", 100)
        df = build_ratio(top_gid, bottom_gid, scale)
    except Exception as e:
        st.error(f"Could not load {title}: {e}")
        return

    df["Signal"] = make_signal(df, title)
    latest = df.iloc[-1]
    st.markdown(f"**Latest signal: {latest['Signal'].upper()}** ({latest['Date']:%d/%m/%Y})")
    st.caption(f"{len(df)} weeks, {df['Date'].min():%d/%m/%Y} to {df['Date'].max():%d/%m/%Y}  |  "
               f"Green triangle up = BUY week, red triangle down = SELL week.")
    show_chart(df, title)

    num = st.column_config.NumberColumn
    table = df[SHOWN_COLS].assign(Signal=df["Signal"].str.upper())
    st.dataframe(
        table.sort_values("Date", ascending=oldest_first),
        use_container_width=True,
        height=700,
        hide_index=True,
        column_config={
            "Date": st.column_config.DateColumn(format="DD/MM/YYYY"),
            "Ratio": num(title, format="%.4f"),
            "RSI": num(format="%.2f"),
            "Moving average": num(format="%.2f"),
            "1Y forward ret %": num(format="%.2f%%"),
            "2Y forward ret %": num(format="%.2f%%"),
        },
    )
    st.subheader(title)
    try:
        scale = BUY_RULES[title].get("scale", 100)
        df = build_ratio(top_gid, bottom_gid, scale)
    except Exception as e:
        st.error(f"Could not load {title}: {e}")
        return

    st.caption(f"Fitted on {len(df)} weeks, {df['Date'].min():%d/%m/%Y} to "
               f"{df['Date'].max():%d/%m/%Y}  |  Slope {df['Slope'].iloc[0]:.10f}  |  "
               f"Intercept {df['Intercept'].iloc[0]:.7f}")
    df["Signal"] = make_signal(df, title)
    latest = df.iloc[-1]
    st.markdown(f"**Latest signal: {latest['Signal'].upper()}** ({latest['Date']:%d/%m/%Y})")
    rule = BUY_RULES[title]
    st.caption(f"Buy when RSI < {rule['rsi']} and Ratio - Lower channel < {rule['diff']}. "
               f"Sell when RSI > {rule['sell_rsi']} and Upper channel - Ratio < {rule['sell_diff']}. "
               f"Green triangle up = buy week, red triangle down = sell week.")
    show_chart(df, title)

    num = st.column_config.NumberColumn
    st.dataframe(
        df.sort_values("Date", ascending=oldest_first),
        use_container_width=True,
        height=700,
        hide_index=True,
        column_config={
            "Date": st.column_config.DateColumn(format="DD/MM/YYYY"),
            "Ratio": num(title, format="%.4f"),
            "RSI": num(format="%.2f"),
            "Moving average": num(format="%.2f"),
            "Slope": num(format="%.10f"),
            "Intercept": num(format="%.9f"),
            "Regression line": num(format="%.9f"),
            "Residual": num(format="%.4f"),
            "Residual SD": num(format="%.4f"),
            "Upper channel": num(format="%.9f"),
            "Lower channel": num(format="%.9f"),
            "Ratio - Lower channel": num(f"{title} - Lower channel", format="%.4f"),
            "Upper channel - Ratio": num(f"Upper channel - {title}", format="%.4f"),
            "1Y forward ret %": num(format="%.2f%%"),
            "2Y forward ret %": num(format="%.2f%%"),
        },
    )