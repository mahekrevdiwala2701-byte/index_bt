"""Client dashboard. Shows the results of the portfolio, without the method behind it.

Run with:  streamlit run app.py   (or double-click run_dashboard.bat)

The page gets results only: values, returns and the funds held now. No signals, weights, scores, trades or
reasons are sent to the browser. The internal tabs are in admin_app.py, behind the "Team login" button at the
bottom. If admin_password is set in the Streamlit secrets, that password is always asked for. If it is not set,
the internal tabs open only on this computer (localhost), never online. The "App 1" button opens app1.py after
the same check, because app1.py also shows the trades and their reasons. All portfolio rules come from the
existing backend (mf_portfolio.py, mf_zone.py, dashboard.py), and the results from portfolio_data.py, which
app1.py uses too: both pages show the same numbers.
"""
import hmac
import io
import json
import logging
import runpy
import time
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import requests
import streamlit as st

if st.session_state.get("open_admin"):              # set only by admin_gate() below
    runpy.run_path(str(Path(__file__).with_name("admin_app.py")))
    st.stop()
if st.session_state.get("open_app1"):               # set only by admin_gate() below
    runpy.run_path(str(Path(__file__).with_name("app1.py")))
    st.stop()

st.set_page_config(page_title="Mutual Fund Portfolio", page_icon="📈", layout="wide",
                   initial_sidebar_state="collapsed")

import mf_portfolio as mfp  # noqa: E402
import mf_zone  # noqa: E402
import tax  # noqa: E402
import portfolio_data as pdata  # noqa: E402
from common import GOLD_SHEET_ID  # noqa: E402
from dashboard import WEIGHT_SCHEMES  # noqa: E402
from portfolio import TRI_FILE, yearly_returns  # noqa: E402
from portfolio_data import COST, MIN_DOUBLED, ONLY_KNOWN_DATA  # noqa: E402  (change them there)

# ---------------------------------------------------------------- settings (not shown to the client)

START = mfp.HISTORY_START
SCHEME = next(iter(WEIGHT_SCHEMES))     # the default weights of the backend
GOLD_DAILY_GID = 0          # daily GOLDBEES tab in the gold Google Sheet
STORMS = 6                  # how many market falls to show

OURS, BENCH = "Our portfolio", "Nifty 500"
TRI_LINES = {"Nifty 100": "nifty100_tri.csv", "Midcap 100": "midcap100_tri.csv", "Smallcap 100": "smallcap100_tri.csv"}
# line on this page -> its name in portfolio_data.py
SAME = {OURS: pdata.FUND, BENCH: pdata.BENCH, **{n: f"{n} TRI" for n in TRI_LINES}}
ASSET = {"Nifty": "Large Cap", "Midcap": "Mid Cap", "Smallcap": "Small Cap", "Gold": "Gold"}


# ---------------------------------------------------------------- calculation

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
    """{"nav": one column per line, every trading day, first day = 100; "week": app1.py's own weekly values;
    "held": funds held at the end; "stats" and "doubling": app1.py's figures}"""
    prices, _ = pdata.inputs()
    end = min(prices["Date"].iloc[-1].date(), mf_zone.last_ir_day())
    res = pdata.calculate(START, end, WEIGHT_SCHEMES[SCHEME], stamp)
    week = pd.DataFrame({n: res["curves"][name] for n, name in SAME.items()})
    prices = prices[prices["Date"] <= pd.Timestamp(end)].reset_index(drop=True)
    tri = {n: read_tri(f) for n, f in TRI_LINES.items()} | {BENCH: read_tri(TRI_FILE.name)}
    gold = daily_gold(prices.set_index("Date")["Gold"].astype(float))
    by_index = dict(zip(("Nifty", "Midcap", "Smallcap"), (tri[n] for n in TRI_LINES)))
    nav = mfp.daily_value(mfp.Prices(prices), res["trades"], week[OURS], by_index, gold, COST)[["After tax"]].set_axis([OURS], axis=1)
    gross = pd.DataFrame(index=nav.index)                       # the lines that never sell, before tax
    for n in (BENCH, *TRI_LINES):
        # the days between two weekly values come from the TRI file, on the same scale as the weekly values
        day = tri[n].reindex(nav.index, method="ffill")
        scale = (res["gross"][SAME[n]] / day.reindex(week.index)).reindex(nav.index, method="ffill")
        gross[n] = day * scale
        nav[n] = tax.after_tax(gross[n], pdata.AMOUNT)
    nav.loc[week.index, list(week)] = week                      # every weekly value is exactly the one of app1.py
    gross["Gold"] = gold.reindex(nav.index, method="ffill")
    nav["Gold"] = tax.after_tax(gross["Gold"], gross["Gold"].iloc[0])
    if nav.isna().any().any():
        raise ValueError("a line has missing prices")
    nav, gross = nav / nav.iloc[0] * 100, gross / gross.iloc[0] * 100
    held = res["held"]
    held = pd.DataFrame({"Type": held["Index"].map(ASSET), "Fund": held["Scheme"].map(fund_name),
                         "Share": held["Weight %"] / 100})
    held = held.groupby(["Type", "Fund"], as_index=False)["Share"].sum()      # nothing about why or when is kept
    return {"nav": nav, "gross": gross, "week": week, "held": held, "stats": res["ratios"], "doubling": res["doubling"]}


def growth(nav: pd.DataFrame, gross: pd.DataFrame, a, days) -> pd.DataFrame:
    """What 1 rupee invested on day a became after tax, on each of the days. A line that never sells pays tax on
    its gain since day a (gross = before tax). Our portfolio pays tax all the time, so its after-tax value is used."""
    out = nav.loc[days] / nav.loc[a]
    for n in out.columns.intersection(gross.columns):
        out[n] = tax.multiple((gross.loc[days, n] / gross.at[a, n]).to_numpy(), a, days)
    return out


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


def storms(nav: pd.DataFrame) -> list:
    """The deepest separate falls of the market, high to low, and what the portfolio did over the same days."""
    s = nav[BENCH]
    down = fall(s)
    rows = []
    for _, part in down[down < 0].groupby((down == 0).cumsum()[down < 0]):
        high, low = s.index[s.index.get_loc(part.index[0]) - 1], part.idxmin()
        after = s.index[s.index > part.index[-1]]
        rows.append({"high": day_number(high), "low": day_number(low), "back": day_number(after[0]) if len(after) else None,
                     "mkt": part.min(), "ours": nav[OURS][low] / nav[OURS][high] - 1,
                     "name": "Covid crash, early 2020" if high.year == low.year == 2020 and low.month == 3 else None})
    rows = sorted(rows, key=lambda r: r["mkt"])[:STORMS]
    return sorted(rows, key=lambda r: r["high"])


def day_number(day) -> int:
    return (pd.Timestamp(day) - pd.Timestamp(0)).days


def page_data(res: dict) -> dict:
    """Everything the browser gets. Results only."""
    nav, week, held, stats = res["nav"], res["week"], res["held"], res["stats"]
    two, gross = nav[[OURS, BENCH]], res["gross"]
    # months are taken from the weekly values too, so that the months of a year add up to app1.py's year
    months = week[[OURS, BENCH]].apply(by_month)
    yearly = yearly_returns({n: week[n] for n in (OURS, BENCH)}, pdata.AMOUNT) / 100
    fell = months[months[BENCH] < 0].mean()
    names = [OURS, *TRI_LINES, "Gold"]
    d = res["doubling"].assign(Line=lambda x: x["Line"].str.removesuffix(" TRI"))
    years, share = (d.pivot(index="Year", columns="Line", values=c)[names] for c in ("Years", "Share"))
    full = years[(share == 1).all(axis=1)]
    rolls = {n: rolling(two, gross, n)[OURS] for n in (1, 3, 5, 7, 10)}
    return {
        "days": [day_number(d) for d in nav.index], "nav": {n: nav[n].round(4).tolist() for n in nav},
        "gross": {n: gross[n].round(4).tolist() for n in gross}, "tax": [tax.LONG_TERM, tax.SHORT_TERM],
        "held": held[["Type", "Fund", "Share"]].values.tolist(),
        "cagr": [stats[SAME[n]]["CAGR %"] / 100 for n in two],
        "worst": [stats[SAME[n]]["Max drawdown %"] / 100 for n in two],
        "falls": {"days": [day_number(x) for x in week.index], **{n: fall(week[n]).round(6).tolist() for n in two}},
        "stats": [[n, m["Final value"], *(m[k] / 100 if k in m else None for k in
                   ("CAGR %", "Total return %", "Volatility %", "Max drawdown %", "Alpha %")),
                   *(m.get(k) for k in ("Beta", "Sharpe", "Sortino", "Calmar", "Information ratio"))] for n, m in stats.items()],
        "capture": {"n": int((months[BENCH] < 0).sum()), "down": fell.tolist()},
        "years": [[int(y), *r] for y, r in zip(yearly.index, yearly.values.tolist())],
        "months": [[p.year, p.month, v] for p, v in months[OURS].items()],
        "trailing": [[n, *r] for n, r in zip(trailing(two, gross).index, trailing(two, gross).values.tolist())],
        "rolling": [[n, r.min(), r.mean(), r.max(), (r > 0).mean()] for n, r in rolls.items() if len(r) >= 250],
        "storms": storms(nav),
        "doubling": {"names": names, "avg": full.mean().to_dict() if len(full) else None,
                     "from": int(full.index.min()) if len(full) else None, "to": int(full.index.max()) if len(full) else None,
                     "rows": [{"x": int(y), "v": [None if pd.isna(v) else v for v in years.loc[y]],
                               "soft": [bool(s < MIN_DOUBLED) for s in share.loc[y]]} for y in years.index]},
        "about": about_text(),
        "warning": None if ONLY_KNOWN_DATA else "These results use some data from after each decision date. "
                                                "An investor at the time could not have achieved them."}


@st.cache_data(ttl=3600, show_spinner=False)
def page_html(stamp: tuple) -> str:
    data = json.dumps(page_data(calculate(stamp)), ensure_ascii=False, allow_nan=False, default=float)
    return PAGE.replace("__DATA__", data.replace("</", "<\\/"))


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


def admin_password() -> str:
    try:
        return str(st.secrets["admin_password"]).strip()
    except Exception:                                           # noqa: BLE001  no secrets file, or no such line
        return ""


def admin_gate(target: str = "open_admin"):
    """Open the internal tabs (or app1.py), after the password if one is set."""
    def enter():
        for k in ("ask_admin", "ask_app1"):
            st.session_state.pop(k, None)
        st.session_state[target] = True
        st.rerun()

    password = admin_password()
    if not password:
        # The browser reports this address, so it only decides while no password is set.
        if urlsplit(st.context.url or "").hostname in ("localhost", "127.0.0.1", "::1"):
            enter()
        st.warning('The admin password is not set yet. In Streamlit, open Manage app > Settings > Secrets and add: '
                   'admin_password = "your password"')
        return
    with st.form("admin_login"):
        typed = st.text_input("Admin password", type="password")
        if st.form_submit_button("Open", type="primary"):
            if hmac.compare_digest(typed.encode(), password.encode()):
                enter()
            time.sleep(1)                                       # slows down guessing
            st.error("Wrong password.")


# ---------------------------------------------------------------- page

STYLE = """<style>
[data-testid='stToolbar'],[data-testid='stDecoration'],[data-testid='stHeader'],footer{display:none}
.stApp{background:#0f1f42;color:#eef3fd}
.block-container{max-width:100%;padding:0 0 1.5rem}
.block-container iframe{display:block;border:0}
[data-testid='stElementContainer']:has(iframe),[data-testid='stElementContainer']:has(iframe) *{height:auto;max-height:none;flex:none}
[data-testid='stElementContainer']:has(iframe),[data-testid='stElementContainer'] div:has(>iframe){height:auto!important;width:100%}
.st-key-bottom{max-width:1360px;margin:0 auto;padding:0 24px}
.stApp [data-testid='stSpinner'] *,.stApp [data-testid='stButton'] button,.stApp [data-testid='stDownloadButton'] button{color:#abbbdc}
.stApp [data-testid='stButton'] button,.stApp [data-testid='stDownloadButton'] button{background:transparent;border-color:#31497d}
.stApp [data-testid='stButton'] button:hover,.stApp [data-testid='stDownloadButton'] button:hover{color:#eef3fd;border-color:#8fa3cc}
</style>"""


def main() -> None:
    if st.session_state.get("ask_admin") or st.session_state.get("ask_app1"):
        st.title("Team login")
        admin_gate("open_app1" if st.session_state.get("ask_app1") else "open_admin")
        if st.button("Back to the dashboard"):
            st.session_state.pop("ask_admin", None)
            st.session_state.pop("ask_app1", None)
            st.rerun()
        return
    st.html(STYLE)
    try:
        with st.spinner("Loading the latest results..."):
            html = page_html(mf_zone.data_stamp())
    except Exception:                                            # noqa: BLE001
        logging.exception("client dashboard: could not be calculated")
        st.error("The latest data could not be loaded. Please try again in a few minutes.")
        html = None
    if html:
        if hasattr(st, "iframe"):
            st.iframe(html, height=1100)                         # the page then sets its own exact height
        else:                                                    # Streamlit before st.iframe
            import streamlit.components.v1 as components
            components.html(html, height=1100, scrolling=True)
    with st.container(key="bottom"):
        left, middle, right = st.columns([4, 1, 1])
        if html:
            with left:
                excel_button()
        # not shown when app1.py itself opened this page: that has its own "Back to app1" button
        if not st.session_state.get("open_client") and middle.button("App 1", width="stretch"):
            st.session_state["ask_app1"] = True
            st.rerun()
        if right.button("Team login", width="stretch"):
            st.session_state["ask_admin"] = True
            st.rerun()


@st.fragment
def excel_button() -> None:
    if "excel" in st.session_state:
        st.download_button("Download the Excel file", st.session_state["excel"], "portfolio_daily_by_quarter.xlsx")
    elif st.button("Prepare Excel: every quarter's investment, day by day"):
        with st.spinner("Preparing the file..."):
            st.session_state["excel"] = quarterly_excel(calculate(mf_zone.data_stamp())["nav"][OURS], 100_000)
        st.rerun(scope="fragment")


# The whole page the client sees. __DATA__ is replaced by page_data().
PAGE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link href="https://fonts.googleapis.com/css2?family=Anek+Latin:wdth,wght@75..125,400..700&display=swap" rel="stylesheet">
<style>
:root{--bg:#0f1f42;--panel:#172b55;--raise:#203768;--line:#31497d;--ink:#eef3fd;--mute:#abbbdc;--ours:#f47230;--mkt:#8fa3cc;--up:#2fb59f;--down:#ee6480}
*{box-sizing:border-box}html{color-scheme:dark}
body{margin:0;background:var(--bg);color:var(--ink);font:400 16px/1.45 "Anek Latin","Segoe UI",system-ui,sans-serif;font-variant-numeric:tabular-nums}
.app{display:grid;grid-template-columns:184px minmax(0,1fr);gap:28px;max-width:1360px;margin:0 auto;padding:24px 24px 12px}
.brand{font-weight:600;font-stretch:88%;font-size:23px;line-height:1.1;margin:4px 0 26px}
nav{display:flex;flex-direction:column;gap:2px}
nav button{all:unset;cursor:pointer;padding:10px 12px;border-radius:6px;color:var(--mute);font-size:16px;white-space:nowrap;border-left:3px solid transparent}
nav button:hover{color:var(--ink)}nav button[aria-selected=true]{background:var(--panel);color:var(--ink);border-left-color:var(--ours);font-weight:600}
:focus-visible{outline:2px solid #9ec1ff!important;outline-offset:2px}
.asof{color:var(--mute);font-size:14px;margin-top:26px}
h1{font-size:clamp(30px,4.3vw,54px);line-height:1.04;font-weight:600;font-stretch:86%;letter-spacing:-.015em;margin:0;text-wrap:balance}
h2{font-size:21px;font-weight:600;margin:0 0 4px;line-height:1.2}p{margin:0}.sub{color:var(--mute);max-width:86ch}
.top{display:flex;justify-content:space-between;align-items:flex-end;gap:20px;flex-wrap:wrap;margin-bottom:14px}
.top .sub{margin-top:8px}
.seg{display:inline-flex;background:var(--panel);border-radius:8px;padding:3px}
.seg button{all:unset;cursor:pointer;padding:6px 13px;border-radius:6px;color:var(--mute);font-size:15px}
.seg button[aria-pressed=true]{background:var(--raise);color:var(--ink);font-weight:600}
.panel{background:var(--panel);border-radius:10px;padding:20px 22px}
.grid{display:grid;gap:16px;margin-top:16px}.g4{grid-template-columns:1.05fr 1.05fr .9fr 1.2fr}.g2{grid-template-columns:3fr 2fr}.g11{grid-template-columns:1fr 1fr}
.big{font-size:40px;line-height:1.05;font-weight:600;font-stretch:86%;margin:8px 0 2px}.ours{color:#ff9257}
.pair{display:grid;grid-template-columns:auto 1fr auto;gap:5px 10px;align-items:center;font-size:15px;margin-top:12px}
.pair i{display:block;height:12px;border-radius:0 4px 4px 0}.pair span{color:var(--mute)}
.key{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:15px;color:var(--mute);margin:0 0 4px}.key b{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:7px;vertical-align:-1px}
.chart{position:relative;width:100%}svg{display:block;width:100%;overflow:visible}svg text{font:400 13px "Anek Latin","Segoe UI",sans-serif;fill:var(--mute)}
.tip{position:absolute;pointer-events:none;background:#081433;border:1px solid var(--line);border-radius:6px;padding:8px 11px;font-size:14px;white-space:nowrap;display:none;z-index:5;line-height:1.5}
.tip b{font-weight:600}.dots{display:flex;flex-wrap:wrap;gap:6px;margin-top:14px}.dots i{width:27px;height:27px;border-radius:5px;font:600 12px/27px "Anek Latin",sans-serif;text-align:center;font-style:normal;color:#fff}
.ctl{display:grid;grid-template-columns:auto 150px 170px;gap:14px 20px;align-items:end;margin-bottom:12px}
label{font-size:15px;color:var(--mute);display:block}
input[type=number],input[type=date]{display:block;width:100%;margin-top:4px;background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:9px 10px;font:inherit}
input[type=range]{width:100%;accent-color:var(--ours);height:28px;margin:0}
.ends{display:flex;justify-content:space-between;color:var(--mute);font-size:14px}
.act{all:unset;cursor:pointer;border:1px solid var(--line);border-radius:6px;padding:8px 14px;font-size:15px;margin-top:14px}.act:hover{background:var(--raise)}
.bars{display:grid;grid-template-columns:auto 1fr;gap:9px 12px;align-items:center;font-size:15px;margin-top:12px}.bars div{display:flex;align-items:center;gap:9px}.bars i{height:18px;border-radius:0 4px 4px 0;flex:none}
.storm{all:unset;cursor:pointer;display:grid;grid-template-columns:1fr;gap:3px;padding:12px 14px;border-radius:8px;width:100%;box-sizing:border-box}
.storm:hover{background:var(--raise)}.storm[aria-pressed=true]{background:var(--raise);box-shadow:inset 3px 0 0 var(--ours)}
.storm .pair{margin-top:3px}
table{border-collapse:collapse;width:100%;font-size:15px}th{font-weight:400;color:var(--mute);text-align:right;padding:7px 9px;border-bottom:1px solid var(--line)}td{text-align:right;padding:7px 9px;border-bottom:1px solid #243c6d}th:first-child,td:first-child{text-align:left}tr:last-child td{border:0}
.scroll{overflow-x:auto}.heat td,.heat th{padding:0;border:0;text-align:center}.heat{border-collapse:separate;border-spacing:3px;min-width:720px;font-size:14px}.heat td{height:29px;border-radius:4px}.heat th{height:26px}.heat .y{font-weight:600}
details{margin-top:14px}summary{cursor:pointer;color:var(--mute)}
.about{color:var(--mute);font-size:14.5px;margin:22px 0 4px;padding-top:16px;border-top:1px solid var(--line)}.about p{max-width:100ch;margin-bottom:3px}.warn{background:#5b2033;padding:10px 14px;border-radius:6px;margin-bottom:14px}
@media(max-width:1050px){.g4{grid-template-columns:1fr 1fr}.g2{grid-template-columns:1fr}}
@media(max-width:760px){.app{display:block;padding:16px 14px}.brand{margin-bottom:12px}nav{flex-direction:row;overflow-x:auto;margin:0 -14px 18px;padding:0 14px 6px}nav button{border-left:0;border-bottom:3px solid transparent;border-radius:6px 6px 0 0}nav button[aria-selected=true]{border-bottom-color:var(--ours)}.asof{display:none}.g4,.g11{grid-template-columns:1fr}.panel{padding:16px 14px}.ctl{grid-template-columns:1fr 1fr}.ctl>:first-child{grid-column:1/-1}.seg button{padding:7px 10px}}
</style></head><body><div class="app"><header><div class="brand">Mutual Fund Portfolio</div><nav role="tablist" aria-label="Sections"></nav><div class="asof" id="asof"></div></header><main><div id="warn"></div><section id="view" role="tabpanel"></section><div class="about" id="about"></div></main></div>
<script>
const D=__DATA__;
const OURS="Our portfolio",MKT="Nifty 500",C={"Our portfolio":"#f47230","Nifty 500":"#8fa3cc","Nifty 100":"#3b82f6","Midcap 100":"#12a594","Smallcap 100":"#c061d8","Gold":"#b98d10"},LINES=Object.keys(C);
const T=D.days,N=T.length,DAY=864e5,V=D.nav,$=s=>document.querySelector(s),view=$("#view");
const dt=k=>new Date(k*DAY),fd=k=>dt(k).toLocaleDateString("en-GB",{day:"numeric",month:"short",year:"numeric",timeZone:"UTC"}),iso=k=>dt(k).toISOString().slice(0,10),mon=k=>dt(k).toLocaleDateString("en-GB",{month:"short",year:"numeric",timeZone:"UTC"});
const inr=x=>(x<0?"-":"")+"₹"+Math.abs(Math.round(x)).toLocaleString("en-IN"),pc=(x,s)=>(x==null||isNaN(x))?"–":((s&&x>0?"+":"")+(x*100).toFixed(1)+"%").replace("-","−");
const short=v=>v>=1e7?"₹"+ +(v/1e7).toFixed(1)+" cr":v>=1e5?"₹"+ +(v/1e5).toFixed(1)+" lakh":"₹"+Math.round(v).toLocaleString("en-IN");
const at=k=>{let a=0,b=N;while(a<b){const m=(a+b)>>1;T[m]<k?a=m+1:b=m}return a};
const addM=(k,m)=>{const d=dt(k),y=d.getUTCFullYear(),n=d.getUTCMonth()+m,last=new Date(Date.UTC(y,n+1,0)).getUTCDate();return Date.UTC(y,n,Math.min(d.getUTCDate(),last))/DAY};
const key=ns=>`<div class="key">${ns.map(n=>`<span><b style="background:${C[n]||"#cbd6ee"}"></b>${n}</span>`).join("")}</div>`;
function ticks(lo,hi,n){const r=(hi-lo)/n||1,p=10**Math.floor(Math.log10(r)),s=[1,2,2.5,5,10].map(x=>x*p).find(x=>x>=r),o=[];for(let v=Math.ceil(lo/s-1e-9)*s;v<=hi+s*1e-6;v+=s)o.push(Math.abs(v)<1e-12?0:v);return o}
let redraw=[];
function lines(el,o){const draw=()=>{
 const W=el.clientWidth,H=o.h||320;if(!W)return;const L=W<520?50:62,R=o.right||12,top=o.top||14,B=26,k=o.days,n=k.length;let lo=Infinity,hi=-Infinity;
 for(const s of o.series)for(const v of s.v){if(v<lo)lo=v;if(v>hi)hi=v}if(o.zero)lo=Math.min(0,lo);const pad=(hi-lo)*.05;hi+=o.zeroTop?0:pad;if(!o.zero)lo-=pad;
 const x=d=>L+(d-k[0])/(k[n-1]-k[0])*(W-L-R),y=v=>top+(hi-v)/(hi-lo)*(H-top-B);let g="";
 for(const b of o.bands||[]){const a=Math.max(b[0],k[0]),z=Math.min(b[1],k[n-1]);if(z>a)g+=`<rect x="${x(a)}" y="${top}" width="${Math.max(2,x(z)-x(a))}" height="${H-top-B}" fill="#0b1836" opacity=".6"/>`}
 for(const t of ticks(lo,hi,W<520?4:5))g+=`<line x1="${L}" x2="${W-R}" y1="${y(t)}" y2="${y(t)}" stroke="#2a4274"/><text x="${L-9}" y="${y(t)+4}" text-anchor="end">${o.fmtAxis(t)}</text>`;
 const span=(k[n-1]-k[0])/365,Y0=dt(k[0]).getUTCFullYear(),cells=Math.max(2,Math.floor((W-L)/62));
 if(span>2.5){const st=Math.ceil(span/cells);for(let q=Y0+1;q<=Y0+span+1;q+=st){const d=Date.UTC(q,0,1)/DAY;if(d<k[n-1])g+=`<text x="${x(d)}" y="${H-6}" text-anchor="middle">${q}</text>`}}
 else{const st=Math.max(1,Math.ceil(span*12/Math.min(cells,8)));for(let q=1;q<span*12+1;q+=st){const e=dt(k[0]),d=Date.UTC(e.getUTCFullYear(),e.getUTCMonth()+q,1)/DAY;if(d<k[n-1]&&x(d)<W-24)g+=`<text x="${x(d)}" y="${H-6}" text-anchor="middle">${dt(d).toLocaleDateString("en-GB",{month:"short",year:"2-digit",timeZone:"UTC"})}</text>`}}
 const step=Math.max(1,Math.floor(n/(W*.9)));
 for(const s of [...o.series].reverse()){let p="";for(let a=0;a<n;a+=step){let m=a;if(o.low)for(let b=a;b<Math.min(n,a+step);b++)if(s.v[b]<s.v[m])m=b;p+=(p?"L":"M")+x(k[m]).toFixed(1)+" "+y(s.v[m]).toFixed(1)}p+="L"+x(k[n-1]).toFixed(1)+" "+y(s.v[n-1]).toFixed(1);
  if(s.area)g+=`<path d="${p}L${x(k[n-1])} ${y(Math.max(lo,Math.min(hi,0)))}L${x(k[0])} ${y(Math.max(lo,Math.min(hi,0)))}Z" fill="${s.c}" opacity=".2"/>`;g+=`<path d="${p}" fill="none" stroke="${s.c}" stroke-width="${s.w||2}" stroke-linejoin="round" ${s.dash?'stroke-dasharray="5 5"':""}/>`}
 for(const m of o.flags||[]){const X=x(m.d),Yy=y(m.v),up=Math.max(top+10,Yy-44);g+=`<line x1="${X}" x2="${X}" y1="${up+6}" y2="${Yy-6}" stroke="#eef3fd" opacity=".6"/><circle cx="${X}" cy="${Yy}" r="5" fill="${C[OURS]}" stroke="#172b55" stroke-width="2"/><text x="${X-(m.left?4:0)}" y="${up}" text-anchor="${m.left?"end":"middle"}" style="fill:#eef3fd;font-weight:600;font-size:14px">${m.t}</text>`}
 el.innerHTML=`<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="${o.label||"Line chart"}">${g}<line class="cur" y1="${top}" y2="${H-B}" stroke="#eef3fd" opacity=".5" style="display:none"/></svg><div class="tip"></div>`;
 const cur=el.querySelector(".cur"),tip=el.querySelector(".tip"),sv=el.querySelector("svg");
 sv.onpointermove=e=>{const px=e.clientX-sv.getBoundingClientRect().left,d=k[0]+(px-L)/(W-L-R)*(k[n-1]-k[0]);let a=0,b=n-1;while(a<b){const m=(a+b)>>1;k[m]<d?a=m+1:b=m}const X=x(k[a]);cur.style.display="";cur.setAttribute("x1",X);cur.setAttribute("x2",X);tip.style.display="block";
  tip.innerHTML=`<b>${fd(k[a])}</b><br>`+o.series.map(s=>`<span style="color:${s.c}">■</span> ${s.n}: <b>${o.fmt(s.v[a])}</b>`).join("<br>");const w=tip.offsetWidth;tip.style.left=Math.max(0,X+14+w>W?X-w-14:X+14)+"px";tip.style.top=top+"px"};
 sv.onpointerleave=()=>{cur.style.display="none";tip.style.display="none"}};
 draw();redraw.push(draw)}
function groups(el,o){const draw=()=>{const W=el.clientWidth,H=o.h||280;if(!W)return;const L=44,B=24,top=10,all=o.rows.flatMap(r=>r.v.filter(v=>v!=null)),hi=Math.max(0,...all)*1.06,lo=Math.min(0,...all)*1.1,y=v=>top+(hi-v)/(hi-lo)*(H-top-B),cw=(W-L)/o.rows.length,bw=Math.min(22,(cw*.78-2*(o.names.length-1))/o.names.length);let g="";
 for(const t of ticks(lo,hi,5))g+=`<line x1="${L}" x2="${W}" y1="${y(t)}" y2="${y(t)}" stroke="#2a4274"/><text x="${L-8}" y="${y(t)+4}" text-anchor="end">${o.axis(t)}</text>`;
 o.rows.forEach((r,i)=>{const X=L+cw*i+(cw-bw*o.names.length-2*(o.names.length-1))/2;r.v.forEach((v,j)=>{if(v==null)return;const a=y(Math.max(0,v)),b=y(Math.min(0,v));g+=`<rect x="${X+j*(bw+2)}" y="${a}" width="${Math.max(1.5,bw)}" height="${Math.max(1,b-a)}" rx="2" fill="${C[o.names[j]]}" opacity="${r.soft&&r.soft[j]?.38:1}"/>`});g+=`<text x="${L+cw*(i+.5)}" y="${H-5}" text-anchor="middle">${cw<34?"’"+String(r.x).slice(2):r.x}</text><rect data-i="${i}" x="${L+cw*i}" y="0" width="${cw}" height="${H}" fill="transparent"/>`});
 el.innerHTML=`<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="${o.label}">${g}</svg><div class="tip"></div>`;const tip=el.querySelector(".tip");
 el.querySelectorAll("[data-i]").forEach(q=>{q.onpointerenter=()=>{const r=o.rows[q.dataset.i];tip.style.display="block";tip.innerHTML=`<b>${r.x}</b><br>`+o.names.map((n,j)=>`<span style="color:${C[n]}">■</span> ${n}: <b>${r.v[j]==null?"not yet":o.fmt(r.v[j])}${r.soft&&r.soft[j]&&r.v[j]!=null?" (too early)":""}</b>`).join("<br>");const X=+q.getAttribute("x")+cw;tip.style.left=Math.max(0,X+tip.offsetWidth>W?X-cw-tip.offsetWidth:X)+"px";tip.style.top="0"};q.onpointerleave=()=>tip.style.display="none"})};draw();redraw.push(draw)}
const pair=(a,b,f)=>{const m=Math.max(Math.abs(a),Math.abs(b));return `<div class="pair"><span>Portfolio</span><i style="width:${Math.abs(a)/m*100}%;background:${C[OURS]}"></i><b>${f(a)}</b><span>Nifty 500</span><i style="width:${Math.abs(b)/m*100}%;background:${C[MKT]}"></i><b>${f(b)}</b></div>`};
const TYPEC={"Large Cap":"#3b82f6","Mid Cap":"#12a594","Small Cap":"#c061d8","Gold":"#b98d10"};
function donut(items,size){let a=-Math.PI/2,g="";const r=size/2,q=r*.62;for(const [n,v] of items){const e=a+v*2*Math.PI-.0001,big=v>.5?1:0,p=(R,t)=>`${r+R*Math.cos(t)} ${r+R*Math.sin(t)}`;g+=`<path d="M${p(r-2,a)}A${r-2} ${r-2} 0 ${big} 1 ${p(r-2,e)}L${p(q,e)}A${q} ${q} 0 ${big} 0 ${p(q,a)}Z" fill="${TYPEC[n]}" stroke="#172b55" stroke-width="2"/>`;a=e}return `<svg viewBox="0 0 ${size} ${size}" style="width:${size}px;flex:none" role="img" aria-label="Split by fund type">${g}</svg>`}
const mix=()=>{const m={};D.held.forEach(h=>m[h[0]]=(m[h[0]]||0)+h[2]);return Object.entries(m).sort((a,b)=>b[1]-a[1])};

let range=null;
function overview(){
 const last=T[N-1],i0=range?Math.max(0,at(addM(last,-range)+1)-1):0,k=T.slice(i0),s=n=>{const b=V[n][i0];return V[n].slice(i0).map(v=>v/b*1e5)},a=s(OURS),b=s(MKT),end=a[a.length-1],flags=[];
 for(const m of [2,5,10,20]){const j=a.findIndex(v=>v>=m*1e5);if(j>0)flags.push({d:k[j],v:a[j],t:`${m} times, ${mon(k[j])}`,left:(k[j]-k[0])/(last-k[0])>.18})}
 const y=D.years,won=y.filter(r=>r[1]>r[2]).length;
 view.innerHTML=`<div class="top"><div><h1>₹1,00,000 became ${inr(end)}</h1><p class="sub">Back-tested. Invested on ${fd(k[0])}, valued on ${fd(last)}. The same money in Nifty 500: ${inr(b[b.length-1])}.</p></div><div class="seg" role="group" aria-label="Period">${[["1Y",12],["3Y",36],["5Y",60],["10Y",120],["All",""]].map(([t,m])=>`<button data-m="${m}" aria-pressed="${(range||"")==m}">${t}</button>`).join("")}</div></div>
 <div class="panel">${key([OURS,MKT])}<div class="chart" id="hero"></div><p class="sub" style="font-size:14px;margin-top:6px">Darker bands are the ${D.storms.length} biggest market falls, from high to low. Open Market storms to see each one.</p></div>
 <div class="grid g4"><div class="panel"><h2>Return per year</h2><p class="sub">Since January 2010</p>${pair(D.cagr[0],D.cagr[1],x=>pc(x))}</div>
 <div class="panel"><h2>In months the market fell</h2><p class="sub">Average fall in those ${D.capture.n} months</p>${pair(D.capture.down[0],D.capture.down[1],x=>pc(x))}</div>
 <div class="panel"><h2>Ahead in ${won} of ${y.length} years</h2><p class="sub">Orange = beat Nifty 500</p><div class="dots">${y.map(r=>`<i title="${r[0]}: ${pc(r[1],1)} against ${pc(r[2],1)}" style="background:${r[1]>r[2]?"#c4501a":"#3a5388"}">${String(r[0]).slice(2)}</i>`).join("")}</div></div>
 <div class="panel"><h2>Where the money is now</h2><div style="display:flex;gap:18px;align-items:center;margin-top:12px">${donut(mix(),112)}<div style="font-size:15px;line-height:1.75">${mix().map(([n,v])=>`<div><b style="display:inline-block;width:11px;height:11px;border-radius:3px;background:${TYPEC[n]};margin-right:7px"></b>${n} <b>${Math.round(v*100)}%</b></div>`).join("")}</div></div></div></div>`;
 lines($("#hero"),{days:k,series:[{n:OURS,v:a,c:C[OURS],w:3,area:1},{n:MKT,v:b,c:C[MKT]}],h:innerWidth<760?260:370,top:26,zero:!range||range>36,flags:innerWidth<760?[]:flags,bands:D.storms.map(q=>[q.high,q.low]),fmt:inr,fmtAxis:short,label:"Growth of one lakh rupees"});
 view.querySelectorAll("[data-m]").forEach(q=>q.onclick=()=>{range=+q.dataset.m||null;show(0)})}

const st={how:"one",amt:{one:100000,sip:10000},start:Math.max(T[0],Date.UTC(2018,0,1)/DAY)};
function xirr(f){const t=f.map(q=>(q[0]-f[0][0])/365),v=r=>f.reduce((s,q,i)=>s+q[1]/(1+r)**t[i],0);let a=-.99,b=10;if(v(a)*v(b)>0)return null;for(let i=0;i<90;i++){const m=(a+b)/2;v(a)*v(m)>0?a=m:b=m}return(a+b)/2}
function invest(){const i0=at(st.start),A=st.amt[st.how],pay=[];if(st.how=="sip")for(let m=0;;m++){const d=addM(st.start,m);if(d>T[N-1])break;pay.push(at(d))}else pay.push(i0);
 const k=T.slice(i0),paid=[],vals={};const lt=pay.map(j=>addM(T[j],12));LINES.forEach(n=>{const g=D.gross[n],o=new Array(N-i0).fill(0);if(g)pay.forEach((j,q)=>{for(let i=j;i<N;i++){const x=g[i]/g[j];o[i-i0]+=A*(x>1?x-(x-1)*D.tax[T[i]>lt[q]?0:1]:x)}});else{let u=0,p=0;for(let i=i0;i<N;i++){while(p<pay.length&&pay[p]==i){u+=A/V[n][i];p++}o[i-i0]=u*V[n][i]}}vals[n]=o});let p=0;for(let i=i0;i<N;i++){while(p<pay.length&&pay[p]==i)p++;paid.push(p*A)}
 const e=k.length-1,rate=n=>k[e]-k[0]<365?null:xirr([...pay.map(j=>[T[j],-A]),[k[e],vals[n][e]]]);return{k,paid,vals,pay,rate,A,e}}
function machine(){const months=[];for(let m=0;;m++){const d=dt(T[0]),q=Date.UTC(d.getUTCFullYear(),d.getUTCMonth()+m,1)/DAY;if(q>T[N-1]-30)break;months.push(Math.max(q,T[0]))}
 view.innerHTML=`<div class="top"><div><h1 id="tmh"></h1><p class="sub" id="tms"></p></div></div><div class="panel"><div class="ctl"><div class="seg" role="group" aria-label="How you invest"><button data-h="one">One time</button><button data-h="sip">Every month (SIP)</button></div><label><span id="al"></span><input type="number" id="amt" min="500" max="1000000000" step="500"></label><label>Start date<input type="date" id="sd" min="${iso(T[0])}" max="${iso(T[N-2])}"></label></div>
 <label for="sl">Drag to go back in time</label><input type="range" id="sl" min="0" max="${months.length-1}"><div class="ends"><span>${mon(months[0])}</span><span>${mon(months[months.length-1])}</span></div></div>
 <div class="grid g2"><div class="panel">${key([OURS,MKT,"Money put in"])}<div class="chart" id="tmc"></div><p class="sub" id="low" style="font-size:15px"></p><button class="act" id="csv">Download daily values (CSV)</button></div><div class="panel"><h2>Same money, other choices</h2><p class="sub">Value on ${fd(T[N-1])}</p><div class="bars" id="cmp"></div></div></div>`;
 const upd=src=>{redraw=[];const r=invest(),end=r.vals[OURS][r.e],put=r.paid[r.e],rt=r.rate(OURS);
  view.querySelectorAll("[data-h]").forEach(q=>q.setAttribute("aria-pressed",q.dataset.h==st.how));$("#al").textContent=st.how=="sip"?"Every month (₹)":"Amount (₹)";if(src!="amt")$("#amt").value=r.A;if(src!="sd")$("#sd").value=iso(st.start);if(src!="sl"){let j=0;while(j<months.length-1&&months[j+1]<=st.start)j++;$("#sl").value=j}
  $("#sl").setAttribute("aria-valuetext",fd(st.start));$("#tmh").textContent=`${inr(put)} would be ${inr(end)} today`.replace("today","now");
  let more="";if(st.how=="one"){const j=r.vals[OURS].findIndex(v=>v>=2*r.A);more=j>0?` It doubled on ${fd(r.k[j])}, after ${((r.k[j]-r.k[0])/365).toFixed(1)} years.`:" It has not doubled yet."}
  $("#tms").textContent=`Back-tested. ${st.how=="sip"?`${r.pay.length} payments of ${inr(r.A)} from`:"Invested on"} ${fd(r.k[0])}. ${rt==null?`Change so far: ${pc(end/put-1,1)}.`:`That is ${pc(rt)} per year.`}${more}`;
  let lo=0,li=0;r.vals[OURS].forEach((v,i)=>{const q=v/r.paid[i]-1;if(q<lo){lo=q;li=i}});$("#low").textContent=lo<0?`At its lowest, on ${fd(r.k[li])}, it was ${pc(-lo)} below the money put in.`:"It was never below the money put in.";
  lines($("#tmc"),{days:r.k,series:[{n:OURS,v:r.vals[OURS],c:C[OURS],w:3,area:1},{n:MKT,v:r.vals[MKT],c:C[MKT]},{n:"Money put in",v:r.paid,c:"#cbd6ee",w:1.5,dash:1}],h:300,zero:1,fmt:inr,fmtAxis:short,label:"Value of your investment"});
  const o=LINES.map(n=>[n,r.vals[n][r.e]]).sort((a,b)=>b[1]-a[1]),mx=o[0][1];$("#cmp").innerHTML=o.map(([n,v])=>`<span>${n}</span><div><i style="width:${v/mx*52}%;background:${C[n]}"></i><b>${inr(v)}</b></div>`).join("");
  $("#csv").onclick=()=>{const t="Date,Money put in,"+LINES.join(",")+"\n"+r.k.map((d,i)=>[iso(d),r.paid[i],...LINES.map(n=>r.vals[n][i].toFixed(2))].join(",")).join("\n")+"\n\n"+D.about.map(x=>`"${x.replace(/"/g,'""')}"`).join("\n"),u=document.createElement("a");u.href=URL.createObjectURL(new Blob(["\ufeff"+t],{type:"text/csv"}));u.download="investment_daily_values.csv";u.click()};fit()};
 view.querySelectorAll("[data-h]").forEach(q=>q.onclick=()=>{st.how=q.dataset.h;upd()});$("#amt").oninput=e=>{const v=+e.target.value;if(v>=500&&v<=1e9){st.amt[st.how]=v;upd("amt")}};$("#amt").onblur=()=>upd();$("#sd").onchange=e=>{const k=Date.parse(e.target.value)/DAY;if(k>=T[0]&&k<=T[N-2]){st.start=k;upd("sd")}else upd()};$("#sl").oninput=e=>{st.start=months[e.target.value];upd("sl")};upd()}

let pick=0;
function storms(){const S=D.storms,better=S.filter(s=>s.ours>s.mkt).length;
 view.innerHTML=`<div class="top"><div><h1>It fell less in ${better} of ${S.length} big market falls</h1><p class="sub">The deepest falls of Nifty 500 since 2010, and what the portfolio did over the same days (back-tested). Choose one to look closer.</p></div></div>
 <div class="grid g2" style="grid-template-columns:${innerWidth>1050?"2fr 3fr":"1fr"}"><div class="panel" style="padding:10px">${S.map((s,i)=>`<button class="storm" data-i="${i}" aria-pressed="${i==pick}"><b>${s.name||mon(s.high)+" to "+mon(s.low)}</b>${pair(s.ours,s.mkt,x=>pc(x,1))}</button>`).join("")}</div>
 <div class="panel"><h2 id="sh"></h2><p class="sub" id="sp" style="margin-bottom:12px"></p>${key([OURS,MKT])}<div class="chart" id="sc"></div></div></div>
 <div class="panel" style="margin-top:16px"><h2>The portfolio's own biggest fall was ${pc(-D.worst[0])}</h2><p class="sub" style="margin-bottom:10px">Nifty 500's was ${pc(-D.worst[1])}. The chart shows how far each was below its previous high, week by week.</p>${key([OURS,MKT])}<div class="chart" id="dd"></div></div>`;
 const go=()=>{redraw=[];const s=S[pick],a=Math.max(0,at(s.high)-15),z=Math.min(N-1,at(s.back||T[N-1])+15),b=at(s.high),k=T.slice(a,z+1),f=n=>V[n].slice(a,z+1).map(v=>v/V[n][b]*1e5);
  view.querySelectorAll(".storm").forEach((q,i)=>q.setAttribute("aria-pressed",i==pick));$("#sh").textContent=s.name||`${mon(s.high)} to ${mon(s.low)}`;
  $("#sp").textContent=`₹1,00,000 at the market high on ${fd(s.high)} was ${inr(1e5*(1+s.ours))} in the portfolio and ${inr(1e5*(1+s.mkt))} in Nifty 500 at the market low on ${fd(s.low)}. ${s.back?`Nifty 500 was back at its high on ${fd(s.back)}.`:"Nifty 500 has not reached that high again yet."}`;
  lines($("#sc"),{days:k,series:[{n:OURS,v:f(OURS),c:C[OURS],w:3},{n:MKT,v:f(MKT),c:C[MKT]}],bands:[[s.high,s.low]],h:340,fmt:inr,fmtAxis:short,label:"Value during this fall"});
  const dd=n=>D.falls[n];lines($("#dd"),{days:D.falls.days,series:[{n:OURS,v:dd(OURS),c:C[OURS],w:2,area:1},{n:MKT,v:dd(MKT),c:C[MKT],w:1.5}],h:230,low:1,zeroTop:1,fmt:x=>pc(x),fmtAxis:x=>Math.round(x*100)+"%",label:"Fall from previous high"});fit()};
 view.querySelectorAll(".storm").forEach(q=>q.onclick=()=>{pick=+q.dataset.i;go()});go()}

function returns(){const M=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"],yr=Object.fromEntries(D.years.map(r=>[r[0],r])),col=v=>{const t=Math.min(1,Math.abs(v)/.1)**.8,a=[32,55,104],b=v<0?[184,50,82]:[15,128,112];return`rgb(${a.map((q,i)=>Math.round(q+(b[i]-q)*t))})`},ys=[...new Set(D.months.map(r=>r[0]))].reverse(),mm={};D.months.forEach(r=>mm[r[0]+"-"+r[1]]=r[2]);const pos=D.months.filter(r=>r[2]>0).length;
 view.innerHTML=`<div class="top"><div><h1>${pos} of ${D.months.length} months ended higher</h1><p class="sub">Back-tested returns up to ${fd(T[N-1])}. After tax on gains. Costs are not deducted.</p></div></div>
 <div class="panel"><h2>Every month of the portfolio</h2><div class="scroll" style="margin-top:8px"><table class="heat"><tr><th></th>${M.map(m=>`<th>${m}</th>`).join("")}<th>Year</th></tr>${ys.map(y=>`<tr><th>${y}</th>${M.map((_,i)=>{const v=mm[y+"-"+(i+1)];return v==null?"<td></td>":`<td style="background:${col(v)}">${(v*100).toFixed(1).replace("-","−")}</td>`}).join("")}<td class="y">${pc(yr[y][1],1)}</td></tr>`).join("")}</table></div><p class="sub" style="font-size:14px">All figures in %, from weekly values. Green = gain, red = loss.</p></div>
 <div class="panel" style="margin-top:16px"><h2>Year by year against Nifty 500</h2>${key([OURS,MKT])}<div class="chart" id="yc"></div></div>
 <div class="grid g11"><div class="panel"><h2>Returns to date</h2><p class="sub">Longer than 1 year = per year</p><table><tr><th>Period</th><th>Portfolio</th><th>Nifty 500</th></tr>${D.trailing.map(r=>`<tr><td>${r[0]}</td><td><b>${pc(r[1],1)}</b></td><td>${pc(r[2],1)}</td></tr>`).join("")}</table></div>
 <div class="panel"><h2>Does holding longer help?</h2><p class="sub">Return per year, for every possible start day</p><table><tr><th>Held for</th><th>Worst</th><th>Average</th><th>Best</th><th>Made money</th></tr>${D.rolling.map(r=>`<tr><td>${r[0]} year${r[0]>1?"s":""}</td><td>${pc(r[1],1)}</td><td><b>${pc(r[2],1)}</b></td><td>${pc(r[3],1)}</td><td>${Math.floor(r[4]*100)}%</td></tr>`).join("")}</table></div></div>
 <div class="panel" style="margin-top:16px"><h2>All the figures</h2><p class="sub">${inr(1e5)} invested on ${fd(T[0])}. Index only = the same weights and dates, with indices and gold instead of funds.</p><div class="scroll"><table><tr><th></th>${["Final value","Per year","Total return","Volatility","Biggest fall","Alpha","Beta","Sharpe","Sortino","Calmar","Information ratio"].map(x=>`<th>${x}</th>`).join("")}</tr>${D.stats.map(r=>`<tr><td>${r[0]}</td><td><b>${inr(r[1])}</b></td>${r.slice(2,7).map((v,i)=>`<td>${pc(v,i==4)}</td>`).join("")}${r.slice(7).map(v=>`<td>${v==null?"–":v.toFixed(2).replace("-","−")}</td>`).join("")}</tr>`).join("")}</table></div></div>`;
 groups($("#yc"),{rows:D.years.map(r=>({x:r[0],v:[r[1],r[2]]})),names:[OURS,MKT],axis:t=>Math.round(t*100)+"%",fmt:x=>pc(x,1),label:"Return in each year"})}

function doubling(){const d=D.doubling,A=d.avg,srt=A?Object.entries(A).sort((a,b)=>a[1]-b[1]):[],mx=A?srt[srt.length-1][1]:1;
 view.innerHTML=`<div class="top"><div><h1>${A?`Money doubled in ${A[OURS].toFixed(1)} years on average`:"Years to double the money"}</h1><p class="sub">Back-tested. Every date is treated as a separate start${A?`, for money invested from ${d.from} to ${d.to}`:""}. On this tab, "Our portfolio" holds the indices and gold on the same dates, not the funds.</p></div></div>
 ${A?`<div class="panel"><h2>The race to double</h2><p class="sub">Shorter bar = faster</p><div class="bars">${srt.map(([n,v])=>`<span>${n}</span><div><i style="width:${v/mx*80}%;background:${C[n]}"></i><b>${v.toFixed(1)} years</b></div>`).join("")}</div></div>`:""}
 <div class="panel" style="margin-top:16px"><h2>Every starting year</h2><p class="sub" style="margin-bottom:8px">Years needed to double</p>${key(d.names)}<div class="chart" id="dc"></div><p class="sub" style="font-size:14.5px;margin-top:8px">Faded bar = too early to judge: only some start days of that year have doubled, so the final number will probably be higher. No bar = nothing has doubled yet.</p>
 <details><summary>See the numbers</summary><div class="scroll"><table><tr><th>Start year</th>${d.names.map(n=>`<th>${n}</th>`).join("")}</tr>${d.rows.map(r=>`<tr><td>${r.x}</td>${r.v.map((v,i)=>`<td>${v==null?"Not yet":v.toFixed(1)+(r.soft[i]?"*":"")}</td>`).join("")}</tr>`).join("")}</table></div><p class="sub">* Too early to judge.</p></details></div>`;
 groups($("#dc"),{rows:d.rows.filter(r=>r.v.some(v=>v!=null)),names:d.names,axis:t=>t,fmt:x=>x.toFixed(1)+" years",h:320,label:"Years to double by starting year"});view.querySelector("details").ontoggle=fit}

function funds(){const h=[...D.held].sort((a,b)=>b[2]-a[2]),mx=h[0][2];
 view.innerHTML=`<div class="top"><div><h1>${h.length} holdings on ${fd(T[N-1])}</h1><p class="sub">What the model portfolio holds now, and how much of it is in each fund.</p></div></div>
 <div class="grid g2" style="grid-template-columns:${innerWidth>1050?"2fr 3fr":"1fr"}"><div class="panel"><h2>By type</h2><div style="display:flex;flex-wrap:wrap;gap:24px;align-items:center;margin-top:16px">${donut(mix(),190)}<div style="line-height:2">${mix().map(([n,v])=>`<div><b style="display:inline-block;width:12px;height:12px;border-radius:3px;background:${TYPEC[n]};margin-right:8px"></b>${n} <b>${pc(v)}</b></div>`).join("")}</div></div></div>
 <div class="panel"><h2>By fund</h2>${h.map(q=>`<div style="margin-top:15px"><div style="display:flex;justify-content:space-between;gap:12px"><span>${q[1]}</span><b>${pc(q[2])}</b></div><div style="height:12px;margin-top:4px;border-radius:0 4px 4px 0;width:${q[2]/mx*100}%;background:${TYPEC[q[0]]}"></div></div>`).join("")}</div></div>`}

const TABS=[["Overview",overview],["Time machine",machine],["Market storms",storms],["Returns",returns],["Doubling",doubling],["Funds held",funds]];let now=0;
function fit(){try{const f=window.frameElement;if(f)f.style.height=Math.ceil($(".app").getBoundingClientRect().height)+8+"px"}catch(e){}}
function show(i){now=i;redraw=[];document.querySelectorAll("nav button").forEach((b,j)=>{b.setAttribute("aria-selected",i==j);b.tabIndex=i==j?0:-1});TABS[i][1]();fit()}
$("nav").innerHTML=TABS.map(t=>`<button role="tab">${t[0]}</button>`).join("");const btn=[...document.querySelectorAll("nav button")];btn.forEach((b,i)=>{b.onclick=()=>show(i);b.onkeydown=e=>{const k={ArrowDown:1,ArrowRight:1,ArrowUp:-1,ArrowLeft:-1}[e.key];if(e.key=="Enter"||e.key==" "){e.preventDefault();show(i)}if(k){e.preventDefault();const j=(i+k+btn.length)%btn.length;show(j);btn[j].focus()}}});
$("#asof").textContent=`Prices up to ${fd(T[N-1])}`;$("#about").innerHTML=D.about.map(x=>`<p>${x}</p>`).join("");if(D.warning)$("#warn").innerHTML=`<div class="warn">${D.warning}</div>`;
let W0=0;new ResizeObserver(()=>{const w=$("main").clientWidth;if(w!=W0){W0=w;redraw.forEach(f=>f())}fit()}).observe($(".app"));show(0);if(document.fonts)document.fonts.ready.then(fit);
</script></body></html>'''

main()