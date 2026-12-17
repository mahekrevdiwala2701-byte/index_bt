"""Shared helpers used by every tab."""
import io
import json
import operator
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st

SHEET_ID = "136p8k3fp8-sU5C0uBm5lVWXLpT_WUKor7vl7hEtEQ3k"

# LargeCap: Google Sheet. MidCap and SmallCap: only the p1.py CSVs
LARGECAP_GID = 981681976   # LargeCap_Weekly tab
MIDCAP_GID = "midcap100"
SMALLCAP_GID = "smallcap100"

DATA_DIR = Path(__file__).resolve().parent / "data"
CSV_FILES = {
    MIDCAP_GID: DATA_DIR / "nifty_midcap100_weekly.csv",
    SMALLCAP_GID: DATA_DIR / "nifty_smallcap100_weekly.csv",
}

# Starting rules. Change them on screen; "Save rules" stores them in signals.json
DEFAULT_RULES = {
    "buy": [
        {"Column": "RSI", "Operator": "<", "Value": 50.5, "Or column": None},
    ],
    "buy_mode": "All conditions (AND)",
    "avoid": [],
    "avoid_mode": "Any condition (OR)",
}
RULES_FILE = Path(__file__).resolve().parent / "signals.json"
OPERATORS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
MODES = ["All conditions (AND)", "Any condition (OR)"]
RULE_COLUMNS = ["Ratio", "RSI", "Moving average", "Residual",
                "Regression line", "Upper channel", "Lower channel", "Ratio - Lower channel"]
WEEKS_1Y = 52          # 1 year of weekly rows

NAMES = {LARGECAP_GID: "LargeCap", MIDCAP_GID: "MidCap", SMALLCAP_GID: "SmallCap"}

RSI_PERIOD = 21  # weeks
MA_PERIOD = 21   # weeks

# channel width = regression line +/- this many standard deviations
CHANNEL_WIDTH = 1.5        # all three dashboards


def to_number(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False), errors="coerce")


@st.cache_data(ttl=300)
def load_sheet(gid: int) -> pd.DataFrame:
    """Date, Close, RSI (21) from one live Google Sheet tab."""
    url = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export"
    r = requests.get(url, params={"format": "csv", "gid": gid}, timeout=30)
    r.raise_for_status()

    empty = ValueError(f"the {NAMES[gid]} weekly tab in the Google Sheet has no data")
    try:
        df = pd.read_csv(io.StringIO(r.content.decode("utf-8")), dtype=str)
    except pd.errors.EmptyDataError:
        raise empty from None
    if df.shape[1] < 3:
        raise empty

    df = df.iloc[:, :3]
    df.columns = ["Date", "Close", "RSI (21)"]
    dates = df["Date"].astype(str).str.strip().str.replace("-", "/", regex=False)
    df["Date"] = pd.to_datetime(dates, format="%d/%m/%Y", errors="coerce")
    df["Close"] = to_number(df["Close"])
    df["RSI (21)"] = to_number(df["RSI (21)"])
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


def match_rules(df: pd.DataFrame, rules: list, mode: str):
    """True/False for each row, or None when there is no complete condition."""
    masks = []
    for rule in rules:
        column, op = rule.get("Column"), rule.get("Operator")
        other, value = rule.get("Or column"), rule.get("Value")
        if column not in df or op not in OPERATORS:
            continue
        if other in df:
            right = df[other]
        elif pd.isna(other) and pd.notna(value):
            right = float(value)
        else:
            continue
        masks.append(OPERATORS[op](df[column], right).to_numpy())
    if not masks:
        return None
    combine = np.logical_and if mode == MODES[0] else np.logical_or
    return combine.reduce(masks)


def make_signal(df: pd.DataFrame, rules: dict) -> np.ndarray:
    """Avoid wins over buy. With no avoid conditions, everything not buy is avoid."""
    buy = match_rules(df, rules["buy"], rules["buy_mode"])
    avoid = match_rules(df, rules["avoid"], rules["avoid_mode"])
    signal = np.full(len(df), "avoid" if avoid is None else "neutral", dtype=object)
    if buy is not None:
        signal[buy] = "buy"
    if avoid is not None:
        signal[avoid] = "avoid"
    return signal


def read_rules() -> dict:
    try:
        return json.loads(RULES_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def edit_rules(title: str) -> dict:
    """Buy / avoid rule editor for one ratio tab."""
    base_key = f"{title}_base"
    if base_key not in st.session_state:  # loaded once, so edits are not reset
        base = {**DEFAULT_RULES, **read_rules().get(title, {})}
        for side in ("buy", "avoid"):  # drop saved rules that use removed columns
            base[side] = [r for r in base[side]
                          if r.get("Column") in RULE_COLUMNS
                          and r.get("Or column") in [None, *RULE_COLUMNS]]
        st.session_state[base_key] = base
    base = st.session_state[base_key]

    rules = {}
    with st.expander("Signal conditions", expanded=False):
        for side, col in zip(("buy", "avoid"), st.columns(2)):
            with col:
                st.markdown(f"**{side.title()} when**")
                rules[f"{side}_mode"] = st.radio(
                    "Match", MODES, index=MODES.index(base[f"{side}_mode"]),
                    horizontal=True, key=f"{title}_{side}_mode")
                table = pd.DataFrame(base[side], columns=["Column", "Operator", "Value", "Or column"])
                table["Value"] = table["Value"].astype(float)
                edited = st.data_editor(
                    table, num_rows="dynamic", hide_index=True, use_container_width=True,
                    key=f"{title}_{side}",
                    column_config={
                        "Column": st.column_config.SelectboxColumn(options=RULE_COLUMNS),
                        "Operator": st.column_config.SelectboxColumn(options=list(OPERATORS)),
                        "Value": st.column_config.NumberColumn(format="%.4f"),
                        "Or column": st.column_config.SelectboxColumn(
                            options=RULE_COLUMNS, help="Compare with a column instead of a number"),
                    })
                rules[side] = [{k: (None if pd.isna(v) else v) for k, v in row.items()}
                               for row in edited.to_dict("records")]
        if st.button("Save rules", key=f"{title}_save"):
            saved = read_rules()
            saved[title] = rules
            RULES_FILE.write_text(json.dumps(saved, indent=2), encoding="utf-8")
            st.success("Saved")
    return rules


def build_ratio(top_gid: int, bottom_gid: int) -> pd.DataFrame:
    """Ratio = top close / bottom close, matched week by week."""
    top = load_index(top_gid)[["Date", "Close"]]
    bottom = load_index(bottom_gid)[["Date", "Close"]]
    # match by week, as the sheet and the CSVs may date the same week differently
    top = top.assign(Week=top["Date"].dt.to_period("W")).drop_duplicates("Week", keep="last")
    bottom = bottom.assign(Week=bottom["Date"].dt.to_period("W")).drop_duplicates("Week", keep="last")
    both = top.merge(bottom.drop(columns="Date"), on="Week", suffixes=("_top", "_bottom"))
    both = both.sort_values("Date")
    if len(both) < 2:
        raise ValueError("the two indices have no weeks in common")

    df = pd.DataFrame({"Date": both["Date"], "Ratio": both["Close_top"] / both["Close_bottom"]*100})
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
    df["Ratio - Lower channel"] = df["Ratio"] - df["Lower channel"]
    df["Signal"] = make_signal(df, DEFAULT_RULES)

    # 1-year returns on the ratio, in %
    df["1Y forward ret %"] = (df["Ratio"].shift(-WEEKS_1Y) / df["Ratio"] - 1) * 100
    df["2Y forward ret %"] = (df["Ratio"].shift(-2 * WEEKS_1Y) / df["Ratio"] - 1) * 100
    return df


def show_ratio_tab(title: str, top_gid: int, bottom_gid: int, oldest_first: bool) -> None:
    st.subheader(title)
    try:
        df = build_ratio(top_gid, bottom_gid)
    except Exception as e:
        st.error(f"Could not load {title}: {e}")
        return

    st.caption(f"Fitted on {len(df)} weeks, {df['Date'].min():%d/%m/%Y} to "
               f"{df['Date'].max():%d/%m/%Y}  |  Slope {df['Slope'].iloc[0]:.10f}  |  "
               f"Intercept {df['Intercept'].iloc[0]:.7f}")
    df["Signal"] = make_signal(df, edit_rules(title))
    latest = df.iloc[-1]
    st.markdown(f"**Latest signal: {latest['Signal'].upper()}** ({latest['Date']:%d/%m/%Y})")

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
            "1Y forward ret %": num(format="%.2f%%"),
            "2Y forward ret %": num(format="%.2f%%"),
        },
    )