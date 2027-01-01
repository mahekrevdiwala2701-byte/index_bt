"""Client dashboard: results of the portfolio, without the method behind it.

Run with:  streamlit run client_dashboard.py

This is a separate app, so a client never sees the internal tabs. The page shows results only: no signals,
weights, scores or trades. All portfolio rules come from the existing backend (mf_portfolio.py, mf_zone.py).
"""
import io
import logging
from datetime import date

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Mutual Fund Portfolio", page_icon="📈", layout="wide",
                   initial_sidebar_state="collapsed")

import mf_portfolio as mfp  # noqa: E402
import mf_zone  # noqa: E402
import tax  # noqa: E402
from common import CHANNEL_WIDTH, GOLD_SHEET_ID, WEEKS_1Y, make_signal  # noqa: E402
from dashboard import INDICES, WEIGHT_SCHEMES  # noqa: E402
from portfolio import TRI_FILE, build_targets, inr, rebalance_bars  # noqa: E402

# ---------------------------------------------------------------- settings (not shown to the client)

# True  = every decision uses only what was known on that date. Safe to show to a client.
# False = the signals and fund scores also use later data, so results look better than anyone could
#         have got. The page then shows a warning at the top.
ONLY_KNOWN_DATA = True

START = mfp.HISTORY_START
SCHEME = next(iter(WEIGHT_SCHEMES))     # the default weights of the backend
COST = 0.0                  # share of every rupee bought or sold, e.g. 0.001 = 0.1%
RISK_FREE = 0.06            # used by the Sharpe ratio
LAG = 1                     # trade one week after the signal, as in the backend
DAYS_PER_YEAR = 252         # trading days
MIN_DOUBLED = 0.95          # below this share of start dates doubled, a figure is not final
GOLD_DAILY_GID = 0          # daily GOLDBEES tab in the gold Google Sheet

OURS, BENCH = "Our portfolio", "Nifty 500"
TRI_LINES = {"Nifty 100": "nifty100_tri.csv", "Midcap 100": "midcap100_tri.csv", "Smallcap 100": "smallcap100_tri.csv"}
OTHERS = [*TRI_LINES, "Gold"]
COLOURS = {OURS: "#257de0", BENCH: "#8b95a5", "Nifty 100": "#12a594", "Midcap 100": "#6e3fc0",
           "Smallcap 100": "#d6409f", "Gold": "#b58900"}
ASSET = {"Nifty": "Large Cap", "Midcap": "Mid Cap", "Smallcap": "Small Cap", "Gold": "Gold"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
INK, MUTED = "#334155", "#64748b"


# ---------------------------------------------------------------- calculation

def signals_known_then(data: dict) -> dict:
    """The backend's signals, but each week's channel is fitted only on the weeks up to it."""
    out = {}
    for title, df in data.items():
        df = df.copy()
        ratio = df["Ratio"].to_numpy(float)
        lower, upper = np.full(len(df), np.nan), np.full(len(df), np.nan)
        for n in range(WEEKS_1Y, len(df) + 1):
            x, y = np.arange(1, n + 1), ratio[:n]
            slope, intercept = np.polyfit(x, y, 1)
            line = intercept + slope * x
            width = CHANNEL_WIDTH * (y - line).std()
            lower[n - 1], upper[n - 1] = line[-1] - width, line[-1] + width
        df["Ratio - Lower channel"], df["Upper channel - Ratio"] = ratio - lower, upper - ratio
        df["Signal"] = make_signal(df, title)
        df["Held"] = df["Signal"].where(df["Signal"] != "avoid").ffill().fillna("none")
        out[title] = df
    return out


def read_tri(file: str) -> pd.Series:
    d = pd.read_csv(TRI_FILE.parent / file, parse_dates=["Date"]).dropna().drop_duplicates("Date", keep="last")
    return d.set_index("Date")["TRI"].astype(float).sort_index()


def daily_gold(weekly: pd.Series) -> pd.Series:
    """Daily gold price. If the daily tab cannot be read, the weekly price is used."""
    try:
        r = requests.get(f"https://docs.google.com/spreadsheets/d/{GOLD_SHEET_ID}/export",
                         params={"format": "csv", "gid": GOLD_DAILY_GID}, timeout=30)
        r.raise_for_status()
        d = pd.read_csv(io.StringIO(r.content.decode("utf-8")), header=None, names=range(26), dtype=str)[[0, 1]]
        day = pd.to_datetime(d[0], format="mixed", errors="coerce").dt.normalize()
        price = pd.to_numeric(d[1].str.replace(",", "", regex=False), errors="coerce")
        s = pd.Series(price.to_numpy(), index=day)
        s = s[s.index.notna() & s.notna()]
        s = s[~s.index.duplicated(keep="last")].sort_index()
        both = pd.concat([weekly, s], axis=1, join="inner")
        if len(both) < 0.9 * len(weekly) or ((both.iloc[:, 0] / both.iloc[:, 1] - 1).abs() > 0.01).any():
            raise ValueError("daily and weekly gold prices do not agree")
        return pd.concat([s[~s.index.isin(weekly.index)], weekly]).sort_index()
    except Exception:                                            # noqa: BLE001
        logging.exception("client dashboard: daily gold not available, weekly prices used")
        return weekly


def fund_name(name: str) -> str:
    """'BANK OF INDIA LARGE CAP FUND' -> 'Bank of India Large Cap Fund'; short names like HDFC stay."""
    if name == mfp.GOLD:
        return "Gold ETF (GOLDBEES)"
    name = name.split(" (")[0]
    if name.isupper():
        keep = {"SBI", "BNP", "OF", "HDFC", "UTI", "ITI", "DSP", "LIC", "MF", "TRUSTMF"}
        name = " ".join(w if w in keep else w.capitalize() for w in name.split()).replace(" OF ", " of ")
    return name


@st.cache_data(ttl=3600, show_spinner=False)
def calculate(stamp: tuple) -> dict:
    """{"nav": one column per line, every trading day, first day = 100; "held": funds held at the end}"""
    prices, data, _ = mfp.index_inputs()
    if ONLY_KNOWN_DATA:
        data = signals_known_then(data)
    end = min(prices["Date"].iloc[-1].date(), mf_zone.last_ir_day())
    prices = prices[prices["Date"] <= pd.Timestamp(end)].reset_index(drop=True)
    targets, _ = build_targets(data, prices, rebalance_bars(prices["Date"], pd.Timestamp(START), 0), LAG,
                               only_on_change=True, rank_w=WEIGHT_SCHEMES[SCHEME])
    basis = mf_zone.KNOWN if ONLY_KNOWN_DATA else mf_zone.WHOLE
    px = mfp.Prices(prices)
    eq, trades, held = mfp.run(px, targets, mfp.zone_picker(basis, (START, end)), COST, 100_000)
    tri = {n: read_tri(f) for n, f in TRI_LINES.items()} | {BENCH: read_tri(TRI_FILE.name)}
    gold = daily_gold(prices.set_index("Date")["Gold"].astype(float))
    by_index = dict(zip(("Nifty", "Midcap", "Smallcap"), (tri[n] for n in TRI_LINES)))
    ours = mfp.daily_value(px, trades, eq, by_index, gold, COST)
    nav = ours[["After tax"]].set_axis([OURS], axis=1)
    gross = pd.DataFrame({n: s.reindex(nav.index, method="ffill") for n, s in
                          {BENCH: tri[BENCH], **{n: tri[n] for n in TRI_LINES}, "Gold": gold}.items()})   # before tax
    for n in gross:
        nav[n] = tax.after_tax(gross[n], gross[n].iloc[0])
    if nav.isna().any().any():
        raise ValueError("a line has missing prices")
    our_tax = ours["Total tax"] / nav[OURS].iloc[0] * 100
    nav = nav / nav.iloc[0] * 100
    held = pd.DataFrame({"Type": held["Index"].map(ASSET), "Fund": held["Scheme"].map(fund_name),
                         "Share": held["Weight %"] / 100})
    held = held.groupby(["Type", "Fund"], as_index=False)["Share"].sum()      # nothing about why or when is kept
    return {"nav": nav, "gross": gross, "tax": our_tax, "held": held}


def growth(nav: pd.DataFrame, gross: pd.DataFrame, a, days) -> pd.DataFrame:
    """What 1 rupee invested on day a became after tax, on each of the days. A line that never sells pays tax on
    its gain since day a (gross = before tax). Our portfolio pays tax all the time, so its after-tax value is used."""
    out = nav.loc[days] / nav.loc[a]
    for n in out.columns.intersection(gross.columns):
        out[n] = tax.multiple((gross.loc[days, n] / gross.at[a, n]).to_numpy(), a, days)
    return out


def tax_since(nav: pd.DataFrame, gross: pd.DataFrame, our_tax: pd.Series, a, days) -> pd.DataFrame:
    """Total tax so far, on each of the days, for 1 rupee invested on day a. our_tax is on the scale of nav."""
    net = growth(nav, gross, a, days)
    return pd.DataFrame({n: (gross.loc[days, n] / gross.at[a, n] - net[n] if n in gross else
                             (our_tax[days] - our_tax[a]) / nav.at[a, n]).clip(lower=0) for n in nav})


def years_between(a, b) -> float:
    return (b - a).days / 365.25


def cagr(s: pd.Series) -> float:
    return (s.iloc[-1] / s.iloc[0]) ** (1 / years_between(s.index[0], s.index[-1])) - 1


def fall(s: pd.Series) -> pd.Series:
    return s / s.cummax() - 1


def trailing(nav: pd.DataFrame, gross: pd.DataFrame) -> pd.DataFrame:
    """Return to the last day. Longer than 1 year = per year."""
    last, rows = nav.index[-1], {}
    for name, months in {"1 month": 1, "3 months": 3, "6 months": 6, "1 year": 12, "3 years": 36,
                         "5 years": 60, "10 years": 120}.items():
        since = last - pd.DateOffset(months=months)
        if since >= nav.index[0]:
            a = nav.loc[:since].index[-1]
            rows[name] = growth(nav, gross, a, nav.index[-1:]).iloc[0] ** (1 / max(1, months / 12)) - 1
    rows["Since start"] = nav.apply(cagr)
    return pd.DataFrame(rows).T


def by_year(nav: pd.DataFrame) -> pd.DataFrame:
    ends = nav.groupby(nav.index.year).last()
    return ends / ends.shift(1).fillna(nav.iloc[0]) - 1


def by_month(s: pd.Series) -> pd.Series:
    ends = s.groupby(s.index.to_period("M")).last()
    return ends / ends.shift(1).fillna(s.iloc[0]) - 1


def rolling(nav: pd.DataFrame, gross: pd.DataFrame, years: int) -> pd.DataFrame:
    """Yearly return of every possible holding period of this length, one row per start day."""
    ends = nav.index + pd.DateOffset(years=years)
    ok = ends <= nav.index[-1]
    end = nav.index[nav.index.searchsorted(ends[ok], side="right") - 1]
    g = pd.DataFrame(nav.loc[end].to_numpy() / nav[ok].to_numpy(), index=nav.index[ok], columns=nav.columns)
    for n in g.columns.intersection(gross.columns):
        g[n] = tax.multiple(gross.loc[end, n].to_numpy() / gross.loc[g.index, n].to_numpy(), g.index, end)
    return g ** (1 / years) - 1


def worst_falls(nav: pd.DataFrame, count: int = 5) -> pd.DataFrame:
    """The deepest separate falls: from a high until that high was reached again."""
    s = nav[OURS]
    down = fall(s)
    rows = []
    for _, part in down[down < 0].groupby((down == 0).cumsum()[down < 0]):
        high = s.index[s.index.get_loc(part.index[0]) - 1]
        low = part.idxmin()
        after = s.index[s.index > part.index[-1]]
        rows.append({"High on": high, "Low on": low, OURS: part.min(), BENCH: nav[BENCH][low] / nav[BENCH][high] - 1,
                     "Back at the high on": after[0] if len(after) else pd.NaT})
    return pd.DataFrame(rows).sort_values(OURS).head(count).reset_index(drop=True)


@st.cache_data(show_spinner=False, max_entries=4)
def doubling(nav: pd.DataFrame, gross: pd.DataFrame) -> tuple:
    """(average years to double by start year, share of start dates that doubled)."""
    day = nav.index.to_numpy()
    out = pd.DataFrame(np.nan, index=nav.index, columns=nav.columns)
    for n in nav:
        v, col = (gross if n in gross else nav)[n].to_numpy(), np.full(len(nav), np.nan)
        long_from = (nav.index + tax.YEAR).to_numpy()
        for i in range(len(v) - 1):
            g = v[i + 1:] / v[i]
            if n in gross:                                       # tax on the gain since this start date
                g = g - np.where(day[i + 1:] > long_from[i], tax.LONG_TERM, tax.SHORT_TERM) * np.maximum(g - 1, 0)
            hit = g >= 2
            j = hit.argmax()
            if hit[j]:
                col[i] = (day[i + 1 + j] - day[i]) / np.timedelta64(1, "D") / 365
        out[n] = col
    g = out.groupby(out.index.year)
    return g.mean(), g.count().div(g.size(), axis=0)


def xirr(flows: list) -> float | None:
    """Yearly return of dated payments: [(day, amount)], money paid in is negative."""
    t = np.array([(d - flows[0][0]).days / 365 for d, _ in flows])
    a = np.array([x for _, x in flows], dtype=float)
    lo, hi = -0.99, 10.0
    value = lambda r: (a / (1 + r) ** t).sum()                   # noqa: E731
    if value(lo) * value(hi) > 0:
        return None
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if value(lo) * value(mid) > 0 else (lo, mid)
    return (lo + hi) / 2


def invest(nav: pd.DataFrame, gross: pd.DataFrame, start: pd.Timestamp, amount: float, monthly: bool) -> tuple:
    """(daily value of every line, money paid in up to each day, payment days)."""
    days = nav.loc[start:].index
    if monthly:
        due = [start + pd.DateOffset(months=k) for k in range(12 * 60) if start + pd.DateOffset(months=k) <= days[-1]]
        paid_on = pd.DatetimeIndex([days[days.searchsorted(d)] for d in due])
    else:
        paid_on = days[:1]
    count = pd.Series(1.0, index=paid_on).groupby(level=0).sum()
    value = pd.DataFrame(0.0, index=days, columns=nav.columns)
    for d, n in count.items():                                   # every payment pays tax on its own gain
        value.loc[d:] += n * amount * growth(nav, gross, d, days[days >= d])
    return value, (count * amount).reindex(days).fillna(0).cumsum(), paid_on


def quarters(s: pd.Series) -> list:
    """[(quarter start, first trading day on or after it)]"""
    q = pd.date_range(pd.Timestamp(START), s.index[-1], freq="QS")
    return [(d, s.index[s.index.searchsorted(d)]) for d in q]


@st.cache_data(show_spinner=False, max_entries=4)
def quarterly_excel(s: pd.Series, amount: float) -> bytes:
    """One column per quarter start, one row per trading day. Values only, no formulas."""
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="xlsxwriter") as xw:
        book = xw.book
        head = book.add_format({"bold": True, "bg_color": "#1F3A5F", "font_color": "white", "align": "center",
                                "num_format": "dd-mmm-yyyy"})
        day = book.add_format({"num_format": "dd-mmm-yyyy", "align": "left"})
        money = book.add_format({"num_format": "[>=10000000]##\\,##\\,##\\,##0;[>=100000]##\\,##\\,##0;##,##0"})
        pct = book.add_format({"num_format": "0.0%;[Red]-0.0%;0.0%", "font_color": "#15803D"})
        plain = book.add_format({"text_wrap": True})
        qs = quarters(s)
        top = book.add_worksheet("Summary")
        for k, c in enumerate(["Invested on", "Bought on", f"Value now of ₹{amount:,.0f}", "Growth", "Lowest point",
                               "Highest point"]):
            top.write(0, k, c, head)
        for r, (q, b) in enumerate(qs, 1):
            part = s.loc[b:] / s[b]
            top.write_datetime(r, 0, q, day)
            top.write_datetime(r, 1, b, day)
            top.write_number(r, 2, amount * part.iloc[-1], money)
            for k, v in enumerate([part.iloc[-1] - 1, part.min() - 1, part.max() - 1], 3):
                top.write_number(r, k, v, pct)
        top.freeze_panes(1, 1)
        top.set_column(0, 5, 24)
        for title, as_money in (("Daily value", True), ("Daily growth %", False)):
            ws = book.add_worksheet(title)
            ws.write(0, 0, "Invested on", head)
            for r, d in enumerate(s.index, 1):
                ws.write_datetime(r, 0, d, day)
            for c, (q, b) in enumerate(qs, 1):
                ws.write_datetime(0, c, q, head)
                i = s.index.get_loc(b)
                part = (s.iloc[i:] / s[b]).to_numpy()
                ws.write_column(i + 1, c, part * amount if as_money else part - 1, money if as_money else pct)
            ws.freeze_panes(1, 1)
            ws.set_column(0, len(qs), 13)
        info = book.add_worksheet("Please read")
        info.set_column(0, 0, 110)
        for r, x in enumerate(about_text()):
            info.write(r, 0, x, plain)
    return bio.getvalue()


# ---------------------------------------------------------------- charts

def pct(x: float, sign: bool = False) -> str:
    return "—" if pd.isna(x) else f"{x:+.1%}" if sign else f"{x:.1%}"


def share_of(hit: pd.Series) -> str:
    """'99%', rounded down, so 100% means every single time."""
    return f"{int(hit.mean() * 100)}%"


def colour(names):
    return alt.Color("Line:N", title=None, legend=alt.Legend(orient="top", symbolOpacity=1),
                     scale=alt.Scale(domain=list(names), range=[COLOURS[n] for n in names]))


def line_chart(wide: pd.DataFrame, axis: alt.Axis, text, height: int = 360, colours: dict = COLOURS,
               every_day: bool = False, taxes: pd.DataFrame | None = None):
    """Lines with one tooltip that shows every value of the day. taxes = total tax of the lines: shown in the tooltip,
    and as a dashed line for the first one."""
    if len(wide) > 800 and not every_day:                                         # long periods: one point a week is enough to draw
        wide = wide.groupby(wide.index.to_period("W")).tail(1)
    names = list(wide.columns)
    wide = wide.rename_axis("Date").reset_index()
    long = wide.melt("Date", names[::-1], var_name="Line", value_name="Value")          # first line drawn on top
    for n in names:
        wide[n] = wide[n].map(text)
        if taxes is not None and n in taxes:
            wide[n] += [f"  (tax {text(v)})" for v in taxes[n].reindex(wide["Date"])]
    long_period = (wide["Date"].iloc[-1] - wide["Date"].iloc[0]).days > 3 * 365
    x = alt.X("Date:T", title=None, axis=alt.Axis(grid=False, format="%Y" if long_period else "%b %y",
                                                  tickCount="year" if long_period else 8, labelOverlap=True))
    lines = alt.Chart(long).mark_line().encode(
        x=x, y=alt.Y("Value:Q", title=None, axis=axis, scale=alt.Scale(zero=False)),
        strokeWidth=alt.condition(alt.datum.Line == names[0], alt.value(2.6), alt.value(1.6)),
        color=alt.Color("Line:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=names, range=[colours[n] for n in names])))
    if taxes is not None:
        dashed = taxes[names[0]].reindex(wide["Date"]).rename("Tax").rename_axis("Date").reset_index()
        lines += alt.Chart(dashed).mark_line(strokeWidth=2, strokeDash=[5, 4], color=colours[names[0]]).encode(
            x=x, y=alt.Y("Tax:Q", title=None, axis=axis))
    near = alt.selection_point(nearest=True, on="pointerover", fields=["Date"], empty=False, clear="pointerout")
    rule = alt.Chart(wide).mark_rule(color="#8b95a5").encode(
        x=x, opacity=alt.condition(near, alt.value(0.7), alt.value(0)),
        tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), *[alt.Tooltip(f"{n}:N") for n in names]]).add_params(near)
    st.altair_chart((lines + rule).properties(height=height), width="stretch")


def rupee_axis() -> alt.Axis:
    return alt.Axis(tickCount=5, labelExpr="datum.value >= 10000000 ? '₹' + format(datum.value / 10000000, '~g') + ' crore' "
                    ": datum.value >= 100000 ? '₹' + format(datum.value / 100000, '~g') + ' lakh' "
                    ": '₹' + format(datum.value, ',.0f')")


def grouped_bars(wide: pd.DataFrame, x: str, height: int = 300):
    names = list(wide.columns)
    long = wide.rename_axis(x).reset_index().melt(x, var_name="Line", value_name="Return")
    st.altair_chart(alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X(f"{x}:O", title=None, sort=[str(i) if isinstance(i, str) else i for i in wide.index],
                axis=alt.Axis(labelAngle=0), scale=alt.Scale(paddingInner=0.3)),
        xOffset=alt.XOffset("Line:N", sort=names),
        y=alt.Y("Return:Q", title=None, axis=alt.Axis(format=".0%", tickCount=5)), color=colour(names),
        tooltip=[f"{x}:O", alt.Tooltip("Line:N", title="Series"), alt.Tooltip("Return:Q", format="+.1%")],
    ).properties(height=height), width="stretch")


def month_heatmap(s: pd.Series):
    m = by_month(s)
    d = pd.DataFrame({"Year": m.index.year.astype(str), "Month": [MONTHS[k - 1] for k in m.index.month],
                      "Return": m.to_numpy()})
    edge = 0.10
    base = alt.Chart(d).encode(
        x=alt.X("Month:O", title=None, sort=MONTHS, axis=alt.Axis(labelAngle=0, orient="top", domain=False, ticks=False)),
        y=alt.Y("Year:O", title=None, sort="descending", axis=alt.Axis(domain=False, ticks=False)),
        tooltip=["Year:O", "Month:O", alt.Tooltip("Return:Q", format="+.1%")])
    cells = base.mark_rect(cornerRadius=3, stroke="white", strokeWidth=2).encode(
        color=alt.Color("Return:Q", legend=None, scale=alt.Scale(
            domain=[-edge, 0, edge], range=["#d9534f", "#f1f5f9", "#257de0"], clamp=True, interpolate="rgb")))
    text = base.mark_text(fontSize=12).encode(
        text=alt.Text("Return:Q", format="+.1%"),
        color=alt.condition(f"abs(datum.Return) > {edge * 0.75}", alt.value("white"), alt.value(INK)))
    st.altair_chart((cells + text).properties(height=27 * d["Year"].nunique() + 30), width="stretch")


# ---------------------------------------------------------------- sections

def overview(nav: pd.DataFrame, gross: pd.DataFrame, our_tax: pd.Series, held: pd.DataFrame):
    last = nav.index[-1]
    left, right = st.columns([3, 2], vertical_alignment="bottom")
    left.markdown("#### Growth of ₹1,00,000")
    choices = {"1Y": 12, "3Y": 36, "5Y": 60, "10Y": 120, "Since start": None}
    pick = right.segmented_control("Period", list(choices), default="Since start", label_visibility="collapsed",
                                   key="period") or "Since start"
    also = st.multiselect("Compare with", [BENCH, *OTHERS], default=[BENCH], key="compare")
    months = choices[pick]
    part = nav if months is None else nav.loc[last - pd.DateOffset(months=months):]
    part = part[[OURS, *also]]
    taxes = tax_since(part, gross, our_tax, part.index[0], part.index) * 100_000
    part = growth(part, gross, part.index[0], part.index) * 100_000
    line_chart(part, rupee_axis(), inr, 380, taxes=taxes)
    st.caption("Dashed line = total tax of the portfolio so far: paid on past sales, plus due if everything is sold that day. "
               "It is already taken off the value lines. Point at the graph to see the tax of every line.")
    if also:
        end = part.iloc[-1]
        st.caption(f"₹1,00,000 on {part.index[0]:%d %b %Y} became: " + " · ".join(f"{n} {inr(end[n])}" for n in part) + ".")

    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("#### Returns to date")
        t = trailing(nav[[OURS, BENCH]], gross)
        t["Difference"] = t[OURS] - t[BENCH]
        show = pd.DataFrame({OURS: t[OURS].map(lambda v: pct(v, True)), BENCH: t[BENCH].map(lambda v: pct(v, True)),
                             "Difference": t["Difference"].map(lambda v: f"{v * 100:+.1f} pts")})
        st.table(show.rename_axis("Period"))
        st.caption("Periods longer than 1 year are per year.")
    with b:
        st.markdown("#### Where the money is now")
        mix = held.groupby("Type", as_index=False)["Share"].sum()
        share_bars(mix, "Type")


def share_bars(d: pd.DataFrame, name: str):
    base = alt.Chart(d).encode(
        y=alt.Y(f"{name}:N", title=None, sort="-x", axis=alt.Axis(labelLimit=330, labelFontSize=13, domain=False, ticks=False)),
        x=alt.X("Share:Q", axis=None, scale=alt.Scale(domain=[0, d["Share"].max() * 1.2])),
        tooltip=[f"{name}:N", alt.Tooltip("Share:Q", format=".1%")])
    text = base.mark_text(align="left", dx=6, color=INK, fontSize=13).encode(text=alt.Text("Share:Q", format=".1%"))
    st.altair_chart((base.mark_bar(color=COLOURS[OURS], cornerRadiusEnd=4, size=22) + text)
                    .properties(height=max(120, 46 * len(d))), width="stretch")


def my_investment(nav: pd.DataFrame, gross: pd.DataFrame, our_tax: pd.Series):
    st.markdown("#### What would my money have become?")
    first, last = nav.index[0].date(), nav.index[-1].date()
    c = st.columns([1.2, 1, 1, 2], vertical_alignment="bottom")
    monthly = c[0].segmented_control("How", ["One time", "Monthly SIP"], default="One time", key="how") == "Monthly SIP"
    amount = c[1].number_input("Amount every month (₹)" if monthly else "Amount (₹)", min_value=500,
                               value=10_000 if monthly else 100_000, step=500 if monthly else 10_000,
                               key="sip_amount" if monthly else "one_amount")
    start = c[2].date_input("Starting on", date(2018, 1, 1), min_value=first, max_value=last, format="DD/MM/YYYY", key="from")
    also = c[3].multiselect("Compare with", [BENCH, *OTHERS], default=[BENCH], key="my_compare")
    value, paid, paid_on = invest(nav[[OURS, *also]], gross, pd.Timestamp(start), amount, monthly)
    if len(value) < 2:
        st.info("Please choose an earlier date.")
        return

    end, total = value.iloc[-1], paid.iloc[-1]
    long_enough = (value.index[-1] - value.index[0]).days >= 365

    def yearly(n):
        if not long_enough:
            return None
        return xirr([*((d, -amount) for d in paid_on), (value.index[-1], end[n])])

    mine = yearly(OURS)
    k = st.columns(4)
    k[0].metric("You put in", inr(total), f"{len(paid_on)} payments" if monthly else f"on {paid_on[0]:%d %b %Y}",
                delta_color="off", delta_arrow="off", border=True)
    k[1].metric("Value now", inr(end[OURS]), f"on {last:%d %b %Y}", delta_color="off", delta_arrow="off", border=True)
    k[2].metric("Gain" if end[OURS] >= total else "Loss", inr(abs(end[OURS] - total)), pct(end[OURS] / total - 1, True), border=True)
    k[3].metric("Return per year", pct(mine) if mine is not None else "—",
                "Shown after 1 year" if mine is None else "Counts the date of each payment" if monthly else "Compounded",
                delta_color="off", delta_arrow="off", border=True)
    chart = value.copy()
    chart["Money put in"] = paid
    taxes = pd.DataFrame(0.0, index=value.index, columns=value.columns)
    for d in paid_on:                                            # every payment has its own tax
        later = value.index[value.index >= d]
        taxes.loc[d:] += amount * tax_since(nav[list(value)], gross, our_tax, d, later)
    line_chart(chart, rupee_axis(), inr, 340, COLOURS | {"Money put in": "#cbd5e1"}, taxes=taxes)
    st.caption("Dashed line = total tax of the portfolio so far: paid on past sales, plus due if everything is sold that day. "
               "It is already taken off the value lines. Point at the graph to see the tax of every line.")
    low = (value[OURS] / paid - 1)
    if low.min() < 0:
        st.caption(f"At the lowest point, on {low.idxmin():%d %b %Y}, the investment was {abs(low.min()):.1%} below the money put in.")
    if also:
        st.table(pd.DataFrame({"Value now": [inr(end[n]) for n in value], "Growth": [pct(end[n] / total - 1, True) for n in value],
                               "Return per year": [pct(r) if (r := yearly(n)) is not None else "—" for n in value]},
                              index=pd.Index(list(value), name="Invested in")))

    st.markdown("#### If you had invested in any quarter")
    s = nav[OURS]
    rows = []
    for q, b in quarters(s):
        p, n = s.loc[b:] / s[b], growth(nav[[BENCH]], gross, b, nav.index[-1:])[BENCH]
        rows.append({"Invested on": q.date(), "₹1,00,000 is now": inr(100_000 * p.iloc[-1]), "Growth": p.iloc[-1] - 1,
                     f"{BENCH} growth": n.iloc[-1] - 1, "Lowest point": p.min() - 1})
    t = pd.DataFrame(rows).iloc[::-1]
    cols = ["Growth", f"{BENCH} growth", "Lowest point"]
    t[cols] *= 100
    st.dataframe(t, hide_index=True, width="stretch", height=320, column_config={
        "Invested on": st.column_config.DateColumn(format="DD MMM YYYY"),
        **{x: st.column_config.NumberColumn(format="%.1f%%") for x in cols}})
    st.caption("Lowest point = the furthest the investment ever was below the starting amount. "
               "If the date was a market holiday, the next trading day is used.")
    if st.button("Prepare the day-by-day Excel"):
        with st.spinner("Preparing the file..."):
            st.session_state["excel"] = quarterly_excel(s, 100_000)
    if "excel" in st.session_state:
        st.download_button("Download the Excel file", st.session_state["excel"], "portfolio_daily_by_quarter.xlsx", type="primary")


def returns(nav: pd.DataFrame, gross: pd.DataFrame):
    two = nav[[OURS, BENCH]]
    st.markdown("#### Return in each year")
    y = by_year(two)
    grouped_bars(y, "Year")
    st.caption(f"{OURS} did better than {BENCH} in {(y[OURS] > y[BENCH]).sum()} of {len(y)} calendar years. "
               f"{y.index[-1]} runs up to {nav.index[-1]:%d %b}.")

    st.markdown("#### Return in each month")
    month_heatmap(nav[OURS])
    m = by_month(nav[OURS])
    st.caption(f"{(m > 0).mean():.0%} of months were positive. Best month {pct(m.max(), True)}, worst month {pct(m.min(), True)}.")

    st.markdown("#### Does holding longer help?")
    rows, marks = [], []
    for n in (1, 3, 5, 7, 10):
        r = rolling(two, gross, n)
        if len(r) < 250:
            continue
        name = f"{n} year" + ("s" if n > 1 else "")
        p = r[OURS]
        rows.append({"Held for": name, "Worst": pct(p.min(), True), "Average": pct(p.mean(), True), "Best": pct(p.max(), True),
                     "Made money": share_of(p > 0) + " of the time", f"Beat {BENCH}": share_of(p > r[BENCH]) + " of the time"})
        marks += [{"Held for": name, "Line": c, "Worst": r[c].min(), "Average": r[c].mean(), "Best": r[c].max()} for c in two]
    d = pd.DataFrame(marks)
    base = alt.Chart(d).encode(
        x=alt.X("Held for:O", title=None, sort=[r["Held for"] for r in rows], axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Line:N", sort=[OURS, BENCH]), color=colour([OURS, BENCH]),
        tooltip=["Held for:O", alt.Tooltip("Line:N", title="Series"),
                 *[alt.Tooltip(f"{c}:Q", format="+.1%") for c in ("Worst", "Average", "Best")]])
    span = base.mark_bar(size=26, cornerRadius=4, opacity=0.35).encode(
        y=alt.Y("Worst:Q", title="Return per year", axis=alt.Axis(format=".0%", tickCount=6)), y2="Best:Q")
    dot = base.mark_circle(size=110, opacity=1).encode(y="Average:Q")
    st.altair_chart((span + dot).properties(height=300), width="stretch")
    st.table(pd.DataFrame(rows).set_index("Held for"))
    st.caption("Every possible start day is tested. Bar = worst to best result, dot = average. All returns are per year. "
               f"The table is for {OURS}.")


def risk(nav: pd.DataFrame):
    two = nav[[OURS, BENCH]]
    st.markdown("#### Fall from the previous high")
    line_chart(fall(two), alt.Axis(tickCount=5, format=".0%"), "{:.1%}".format, 300, every_day=True)
    a, b = st.columns([3, 2], gap="large")
    with a:
        st.markdown("#### The five biggest falls")
        f = worst_falls(nav)
        day = lambda x: "Not yet" if pd.isna(x) else f"{x:%d %b %Y}"              # noqa: E731
        st.table(pd.DataFrame({"High on": f["High on"].map(day), "Low on": f["Low on"].map(day), OURS: f[OURS].map(pct),
                               f"{BENCH}, same days": f[BENCH].map(pct), "Recovered on": f["Back at the high on"].map(day)}
                              ).set_index("High on"))
    with b:
        st.markdown("#### Risk in numbers")
        r = two.pct_change().dropna()
        vol = r.std() * np.sqrt(DAYS_PER_YEAR)
        y = by_year(two)
        full = y.iloc[:-1] if nav.index[-1].month < 12 else y
        rows = {"Return per year": two.apply(cagr).map(pct), "Ups and downs (volatility)": vol.map(pct),
                "Biggest fall": fall(two).min().map(pct), "Worst year": full.min().map(lambda v: pct(v, True)),
                "Best year": full.max().map(lambda v: pct(v, True)),
                "Sharpe ratio": ((r.mean() * DAYS_PER_YEAR - RISK_FREE) / vol).map("{:.2f}".format)}
        st.table(pd.DataFrame(rows).T.rename_axis("Measure"))
        st.caption(f"Sharpe ratio = return above {RISK_FREE:.0%} for each unit of ups and downs. Higher is better.")


def doubling_section(nav: pd.DataFrame, gross: pd.DataFrame):
    names = [OURS, *OTHERS]
    st.markdown("#### How many years to double the money?")
    years, share = doubling(nav[names], gross)
    full = years[(share == 1).all(axis=1)]
    if len(full):
        avg = full.mean()
        for col, n in zip(st.columns(len(names)), names):
            col.metric(n, f"{avg[n]:.1f} years", border=True)
        st.caption(f"Average for money invested from {full.index.min()} to {full.index.max()}, "
                   "the years in which every start date has doubled for all five.")
    long = years.rename_axis("Year").reset_index().melt("Year", var_name="Line", value_name="Years")
    long["Share"] = share.rename_axis("Year").reset_index().melt("Year", value_name="Share")["Share"]
    long = long[long["Share"] > 0].assign(Final=lambda d: d["Share"] >= MIN_DOUBLED)
    if long.empty:
        st.info("Nothing has doubled yet.")
        return
    st.altair_chart(alt.Chart(long).mark_bar(cornerRadiusEnd=2).encode(
        x=alt.X("Year:O", title="Year the money was invested", axis=alt.Axis(labelAngle=0), scale=alt.Scale(paddingInner=0.25)),
        xOffset=alt.XOffset("Line:N", sort=names, scale=alt.Scale(paddingInner=0.1)),
        y=alt.Y("Years:Q", title="Years to double", axis=alt.Axis(tickCount=5)), color=colour(names),
        opacity=alt.condition("datum.Final", alt.value(1), alt.value(0.35)),
        tooltip=[alt.Tooltip("Year:O", title="Invested in"), alt.Tooltip("Line:N", title="Series"),
                 alt.Tooltip("Years:Q", title="Years to double", format=".1f"),
                 alt.Tooltip("Share:Q", title="Start dates doubled", format=".0%")]).properties(height=360), width="stretch")
    st.caption("Shorter bar = money doubled faster. Light bar = too early to judge: only some start dates of that year "
               "have doubled, so the final number will probably be higher. No bar = nothing has doubled yet.")


def holdings(nav: pd.DataFrame, held: pd.DataFrame):
    st.markdown(f"#### Funds held on {nav.index[-1]:%d %b %Y}")
    share_bars(held, "Fund")
    t = held.sort_values("Share", ascending=False)
    st.table(pd.DataFrame({"Type": t["Type"].to_numpy(), "Share of portfolio": t["Share"].map(pct).to_numpy()},
                          index=pd.Index(t["Fund"], name="Fund")))


def about_text() -> list:
    look = ("Decisions use only data that was available on each date, except fund size: today's figure is used to settle ties." if ONLY_KNOWN_DATA else
            "The model uses some data from after each decision date, so an investor at the time could not have achieved "
            "this result.")
    cost = "Transaction costs and exit load are" if COST == 0 else f"A cost of {COST:.2%} per trade is included. Exit load is"
    return [
        "These results are a back-test: today's method applied to past data. They are not the record of a real account.",
        look,
        f"{cost} not deducted, and would lower the result. Fund values are regular-plan NAVs, after fund expenses.",
        f"{tax.TEXT}. Every value is what is left after tax if all of it is sold on that day. "
        "The yearly tax-free amount, cess and surcharge are not counted.",
        "Only funds that exist today are included, which can flatter past results.",
        "Nifty 500, Nifty 100, Midcap 100 and Smallcap 100 are total return indices (dividends included). Gold is the GOLDBEES price.",
        "Mutual fund investments are subject to market risks. Past performance does not guarantee future returns.",
        "This page is for information. It is not personal investment advice."]


# ---------------------------------------------------------------- page

def main() -> None:
    st.html("<style>[data-testid='stToolbar'],[data-testid='stDecoration'],footer{display:none}"
            ".block-container{max-width:1240px;padding-top:2.5rem}"
            "[data-testid='stMetricValue']{font-variant-numeric:tabular-nums}</style>")
    st.title("Mutual Fund Portfolio")
    try:
        with st.spinner("Loading the latest data..."):
            res = calculate(mf_zone.data_stamp())
    except Exception:                                            # noqa: BLE001
        logging.exception("client dashboard: could not be calculated")
        st.error("The latest data could not be loaded. Please try again in a few minutes.")
        return
    nav, gross, held = res["nav"], res["gross"], res["held"]
    first, last = nav.index[0], nav.index[-1]
    st.caption(f"Back-tested results, {first:%d %b %Y} to {last:%d %b %Y}. After tax on gains. Costs are not deducted. "
               "Past performance does not guarantee future returns.")
    if not ONLY_KNOWN_DATA:
        st.warning("These results use some data from after each decision date. An investor at the time could not have achieved them.")

    two = nav[[OURS, BENCH]]
    rate, worst = two.apply(cagr), fall(two).min()
    r3 = rolling(two, gross, 3)
    k = st.columns(4)
    k[0].metric("₹1,00,000 became", inr(1000 * nav[OURS].iloc[-1]), f"{BENCH}: {inr(1000 * nav[BENCH].iloc[-1])}",
                delta_color="off", delta_arrow="off", border=True)
    k[1].metric("Return per year", pct(rate[OURS]), f"{BENCH}: {pct(rate[BENCH])}", delta_color="off", delta_arrow="off", border=True)
    k[2].metric("Biggest fall", pct(worst[OURS]), f"{BENCH}: {pct(worst[BENCH])}", delta_color="off", delta_arrow="off", border=True)
    k[3].metric("Made money over 3 years", share_of(r3[OURS] > 0), f"{BENCH}: {share_of(r3[BENCH] > 0)} of start days",
                delta_color="off", delta_arrow="off", border=True)

    sections = {"Overview": lambda: overview(nav, gross, res["tax"], held), "My investment": lambda: my_investment(nav, gross, res["tax"]),
                "Returns": lambda: returns(nav, gross), "Risk": lambda: risk(nav),
                "Years to double": lambda: doubling_section(nav, gross), "Funds held": lambda: holdings(nav, held)}
    for tab, draw in zip(st.tabs(list(sections)), sections.values()):
        with tab:
            st.fragment(draw)()                                  # a choice in one tab does not rerun the others
    st.divider()
    st.markdown("**About these numbers**")
    st.caption("  \n".join(about_text()))


main()