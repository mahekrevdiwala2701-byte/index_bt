"""Client dashboard. Shows the results of the portfolio, without the method behind it.

Run with:  streamlit run app.py   (or double-click run_dashboard.bat)

The page gets results only: values, returns and the funds held now. No signals, weights, scores, trades or
reasons are sent to the browser. The internal tabs are in admin_app.py, behind the "Team login" button at the
bottom. If admin_password is set in the Streamlit secrets, that password is always asked for. If it is not set,
the internal tabs open only on this computer (localhost), never online. The "App 1" button opens app1.py after
the same check, because app1.py also shows the trades and their reasons. All portfolio rules come from the
existing backend (mf_portfolio.py, mf_zone.py, dashboard.py), and the results from portfolio_data.py, which
app1.py uses too: both pages show the same numbers. The dates and weights chosen in app1.py are used here as well;
without a choice both pages show the full history with the default weights.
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
import streamlit as st

if st.session_state.get("open_admin"):              # set only by admin_gate() below
    runpy.run_path(str(Path(__file__).with_name("admin_app.py")))
    st.stop()
if st.session_state.get("open_app1"):               # set only by admin_gate() below
    runpy.run_path(str(Path(__file__).with_name("app1.py")))
    st.stop()

st.set_page_config(page_title="Mutual Fund Portfolio", page_icon="📈", layout="wide",
                   initial_sidebar_state="collapsed")

import mf_backend  # noqa: E402
import tax  # noqa: E402
import portfolio_data as pdata  # noqa: E402
from portfolio import TRI_FILE, WEEKS_PER_YEAR, yearly_returns  # noqa: E402
from portfolio_data import COST, MIN_DOUBLED, ONLY_KNOWN_DATA  # noqa: E402  (change them there)

# ---------------------------------------------------------------- names of the lines

OURS, INDEX, BENCH = "Our portfolio", pdata.INDEX, "Nifty 500"
TRI_LINES = {"Nifty 100": "nifty100_tri.csv", "Midcap 100": "midcap100_tri.csv", "Smallcap 100": "smallcap100_tri.csv"}
# line on this page -> its name in portfolio_data.py
SAME = {OURS: pdata.FUND, INDEX: pdata.INDEX, BENCH: pdata.BENCH, **{n: f"{n} TRI" for n in TRI_LINES}}


# ---------------------------------------------------------------- calculation

def read_tri(file: str) -> pd.Series:
    d = pd.read_csv(TRI_FILE.parent / file, parse_dates=["Date"]).dropna().drop_duplicates("Date", keep="last")
    return d.set_index("Date")["TRI"].astype(float).sort_index()


@st.cache_data(show_spinner=False, max_entries=10)
def calculate(made: float, _res: dict) -> dict:
    """The daily values behind this page, from the result of portfolio_data.py (made = when it was calculated).
    {"nav": one column per line, every trading day, 100 = the money invested; "week": app1.py's own weekly values;
    "held": funds held at the end; "stats" and "doubling": app1.py's figures}"""
    res, prices = _res, _res["prices"]
    week = pd.DataFrame({n: res["curves"][name] for n, name in SAME.items()})
    prices = prices[prices["Date"] <= week.index[-1]].reset_index(drop=True)
    tri = {n: read_tri(f) for n, f in TRI_LINES.items()} | {BENCH: read_tri(TRI_FILE.name)}
    gold = mf_backend.daily_gold(prices.set_index("Date")["Gold"].astype(float))
    nav = res["daily"].to_frame(OURS)                           # the daily value of the MF Backend tab
    nav[INDEX] = res["index_daily"].reindex(nav.index, method="ffill")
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
    nav["Gold"] *= pdata.AMOUNT / gross["Gold"].iloc[0]
    nav, gross = nav / pdata.AMOUNT * 100, gross / gross.iloc[0] * 100
    return {"nav": nav, "gross": gross, "week": week, "held": pdata.holdings(res["held"]), "stats": res["ratios"], "doubling": res["doubling"]}


def growth(nav: pd.DataFrame, gross: pd.DataFrame, a, days) -> pd.DataFrame:
    """What 1 rupee invested on day a became after tax, on each of the days. A line that never sells pays tax on
    its gain since day a (gross = before tax). Our portfolio pays tax all the time, so its after-tax value is used."""
    out = nav.loc[days] / nav.loc[a]
    for n in out.columns.intersection(gross.columns):
        out[n] = tax.multiple((gross.loc[days, n] / gross.at[a, n]).to_numpy(), a, days)
    return out


def trailing(nav: pd.DataFrame, gross: pd.DataFrame) -> pd.DataFrame:
    """Return to the last day. Longer than 1 year = per year."""
    last, rows = nav.index[-1], {}
    for name, months in {"1 month": 1, "3 months": 3, "6 months": 6, "1 year": 12, "3 years": 36,
                         "5 years": 60, "10 years": 120}.items():
        since = last - pd.DateOffset(months=months)
        if since >= nav.index[0]:
            a = nav.loc[:since].index[-1]
            rows[name] = growth(nav, gross, a, nav.index[-1:]).iloc[0] ** (1 / max(1, months / 12)) - 1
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
    q = pd.date_range(s.index[0].to_period("Q").start_time, s.index[-1], freq="QS")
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
    to_date = trailing(two, gross)
    to_date.loc["Since start"] = [stats[SAME[n]]["CAGR %"] / 100 for n in two]
    rolls = {n: rolling(two, gross, n)[OURS] for n in (1, 3, 5, 7, 10)}
    return {
        "days": [day_number(d) for d in nav.index], "nav": {n: nav[n].round(4).tolist() for n in nav},
        "gross": {n: gross[n].round(4).tolist() for n in gross}, "tax": [tax.LONG_TERM, tax.SHORT_TERM], "taxText": tax.TEXT,
        "riskFree": pdata.RISK_FREE, "weeksPerYear": WEEKS_PER_YEAR,
        "held": held[["Type", "Fund", "Share"]].values.tolist(),
        "cagr": [stats[SAME[n]]["CAGR %"] / 100 for n in two],
        "weeks": [day_number(x) for x in week.index],
        "stats": [[n, m["Final value"], *(m[k] / 100 if k in m else None for k in
                   ("CAGR %", "Total return %", "Volatility %", "Max drawdown %", "Alpha %")),
                   *(m.get(k) for k in ("Beta", "Sharpe", "Sortino", "Calmar", "Information ratio"))] for n, m in stats.items()],
        "capture": {"n": int((months[BENCH] < 0).sum()), "down": fell.tolist()},
        "years": [[int(y), *r] for y, r in zip(yearly.index, yearly.values.tolist())],
        "months": [[p.year, p.month, *v] for p, v in zip(months.index, months[[OURS, BENCH]].to_numpy().tolist())],
        "trailing": [[n, *r] for n, r in zip(to_date.index, to_date.values.tolist())],
        "rolling": [[n, r.min(), r.mean(), r.max(), (r > 0).mean()] for n, r in rolls.items() if len(r) >= 250],
        "doubling": {"names": names, "avg": full.mean().to_dict() if len(full) else None,
                     "from": int(full.index.min()) if len(full) else None, "to": int(full.index.max()) if len(full) else None,
                     "rows": [{"x": int(y), "v": [None if pd.isna(v) else v for v in years.loc[y]],
                               "soft": [bool(s < MIN_DOUBLED) for s in share.loc[y]]} for y in years.index]},
        "about": about_text(),
        "warning": None if ONLY_KNOWN_DATA else "These results use some data from after each decision date. "
                                                "An investor at the time could not have achieved them."}


def no_nan(x):
    """Figures that do not exist in a short period (no month fell, for example) are sent as empty."""
    if isinstance(x, dict):
        return {k: no_nan(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [no_nan(v) for v in x]
    return None if isinstance(x, float) and pd.isna(x) else x


@st.cache_data(show_spinner=False, max_entries=10)
def page_html(made: float, _res: dict) -> str:
    data = json.dumps(no_nan(page_data(calculate(made, _res))), ensure_ascii=False, allow_nan=False, default=float)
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
            res = pdata.result()
            html = page_html(res["made"], res)
    except Exception as e:                                       # noqa: BLE001
        logging.exception("client dashboard: could not be calculated")
        pdata.show_error("The latest data could not be loaded. Please try again in a few minutes.", e)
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
                excel_button(res)
        # not shown when app1.py itself opened this page: that has its own "Back to app1" button
        if not st.session_state.get("open_client") and middle.button("App 1", width="stretch"):
            st.session_state["ask_app1"] = True
            st.rerun()
        if right.button("Team login", width="stretch"):
            st.session_state["ask_admin"] = True
            st.rerun()


@st.fragment
def excel_button(res: dict) -> None:
    made, file = st.session_state.get("excel_file", (None, None))
    if made == res["made"]:                                     # a file of other dates or weights is not offered
        st.download_button("Download the Excel file", file, "portfolio_daily_by_quarter.xlsx")
    elif st.button("Prepare Excel: every quarter's investment, day by day"):
        with st.spinner("Preparing the file..."):
            st.session_state["excel_file"] = (res["made"], quarterly_excel(calculate(res["made"], res)["nav"][OURS], pdata.AMOUNT))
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
.ctl{display:grid;grid-template-columns:170px 170px;gap:14px 20px;align-items:end;margin-bottom:12px}
label{font-size:15px;color:var(--mute);display:block}
input[type=number],input[type=date]{display:block;width:100%;margin-top:4px;background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:9px 10px;font:inherit}
input[type=range]{width:100%;accent-color:var(--ours);height:28px;margin:0}
.ends{display:flex;justify-content:space-between;color:var(--mute);font-size:14px}
.act{all:unset;cursor:pointer;border:1px solid var(--line);border-radius:6px;padding:8px 14px;font-size:15px;margin-top:14px}.act:hover{background:var(--raise)}
.bars{display:grid;grid-template-columns:auto 1fr;gap:9px 12px;align-items:center;font-size:15px;margin-top:12px}.bars div{display:flex;align-items:center;gap:9px}.bars i{height:18px;border-radius:0 4px 4px 0;flex:none}
.worms{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px;margin-top:12px}
.worm{all:unset;cursor:pointer;box-sizing:border-box;padding:10px 12px;border-radius:8px;background:var(--bg);border:1px solid transparent}.worm:hover{background:var(--raise)}.worm[aria-pressed=true]{background:var(--raise);border-color:var(--ours)}
.worm div{display:flex;justify-content:space-between;font-size:15px;margin-bottom:4px}.worm span{color:var(--mute)}
.pick{all:unset;cursor:pointer;padding:5px 11px;border-radius:6px;border:1px solid var(--line);font-size:15px;color:var(--mute);opacity:.65}.pick[aria-pressed=true]{opacity:1;color:var(--ink);background:var(--raise)}.pick b{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:7px;vertical-align:-1px}
table{border-collapse:collapse;width:100%;font-size:15px}th{font-weight:400;color:var(--mute);text-align:right;padding:7px 9px;border-bottom:1px solid var(--line)}td{text-align:right;padding:7px 9px;border-bottom:1px solid #243c6d}th:first-child,td:first-child{text-align:left}tr:last-child td{border:0}
.scroll{overflow-x:auto}.cmp{min-width:1000px}.cmp th,.cmp td{white-space:nowrap}.heat td,.heat th{padding:0;border:0;text-align:center}.heat{border-collapse:separate;border-spacing:3px;min-width:720px;font-size:14px}.heat td{height:29px;border-radius:4px}.heat th{height:26px}.heat .y{font-weight:600}
details{margin-top:14px}summary{cursor:pointer;color:var(--mute)}
.about{color:var(--mute);font-size:14.5px;margin:22px 0 4px;padding-top:16px;border-top:1px solid var(--line)}.about p{max-width:100ch;margin-bottom:3px}.warn{background:#5b2033;padding:10px 14px;border-radius:6px;margin-bottom:14px}
@media(max-width:1050px){.g4{grid-template-columns:1fr 1fr}.g2{grid-template-columns:1fr}}
@media(max-width:760px){.app{display:block;padding:16px 14px}.brand{margin-bottom:12px}nav{flex-direction:row;overflow-x:auto;margin:0 -14px 18px;padding:0 14px 6px}nav button{border-left:0;border-bottom:3px solid transparent;border-radius:6px 6px 0 0}nav button[aria-selected=true]{border-bottom-color:var(--ours)}.asof{display:none}.g4,.g11{grid-template-columns:1fr}.panel{padding:16px 14px}.ctl{grid-template-columns:1fr 1fr}.seg button{padding:7px 10px}}
</style></head><body><div class="app"><header><div class="brand">Mutual Fund Portfolio</div><nav role="tablist" aria-label="Sections"></nav><div class="asof" id="asof"></div></header><main><div id="warn"></div><section id="view" role="tabpanel"></section><div class="about" id="about"></div></main></div>
<script>
const D=__DATA__;
const OURS="Our portfolio",MKT="Nifty 500",C={"Our portfolio":"#f47230","Nifty 500":"#8fa3cc","Nifty 100":"#3b82f6","Midcap 100":"#12a594","Smallcap 100":"#c061d8","Gold":"#b98d10","Index only":"#ffd84d"},IDX="Index only",LINES=[OURS,MKT,"Nifty 100","Midcap 100","Smallcap 100","Gold"],COMPARE=[OURS,IDX,MKT,"Nifty 100","Midcap 100","Smallcap 100"];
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
 const last=T[N-1],i0=range?Math.max(0,at(addM(last,-range)+1)-1):0,k=T.slice(i0),s=n=>{const b=i0?V[n][i0]:100;return V[n].slice(i0).map(v=>v/b*1e5)},a=s(OURS),b=s(MKT),end=a[a.length-1],flags=[];
 for(const m of [2,5,10,20]){const j=a.findIndex(v=>v>=m*1e5);if(j>0)flags.push({d:k[j],v:a[j],t:`${m} times, ${mon(k[j])}`,left:(k[j]-k[0])/(last-k[0])>.18})}
 const y=D.years,won=y.filter(r=>r[1]>r[2]).length;
 view.innerHTML=`<div class="top"><div><h1>₹1,00,000 became ${inr(end)}</h1><p class="sub">Back-tested. Invested on ${fd(k[0])}, valued on ${fd(last)}. The same money in Nifty 500: ${inr(b[b.length-1])}.</p></div><div class="seg" role="group" aria-label="Period">${[["1Y",12],["3Y",36],["5Y",60],["10Y",120],["All",""]].map(([t,m])=>`<button data-m="${m}" aria-pressed="${(range||"")==m}">${t}</button>`).join("")}</div></div>
 <div class="panel">${key([OURS,MKT])}<div class="chart" id="hero"></div></div>
 <div class="grid g4"><div class="panel"><h2>Return per year</h2><p class="sub">Since ${mon(T[0])}</p>${pair(D.cagr[0],D.cagr[1],x=>pc(x))}</div>
 <div class="panel"><h2>In months the market fell</h2><p class="sub">Average fall in those ${D.capture.n} months</p>${pair(D.capture.down[0],D.capture.down[1],x=>pc(x))}</div>
 <div class="panel"><h2>Ahead in ${won} of ${y.length} years</h2><p class="sub">Orange = beat Nifty 500</p><div class="dots">${y.map(r=>`<i title="${r[0]}: ${pc(r[1],1)} against ${pc(r[2],1)}" style="background:${r[1]>r[2]?"#c4501a":"#3a5388"}">${String(r[0]).slice(2)}</i>`).join("")}</div></div>
 <div class="panel"><h2>Where the money is now</h2><div style="display:flex;gap:18px;align-items:center;margin-top:12px">${donut(mix(),112)}<div style="font-size:15px;line-height:1.75">${mix().map(([n,v])=>`<div><b style="display:inline-block;width:11px;height:11px;border-radius:3px;background:${TYPEC[n]};margin-right:7px"></b>${n} <b>${Math.round(v*100)}%</b></div>`).join("")}</div></div></div></div>`;
 lines($("#hero"),{days:k,series:[{n:OURS,v:a,c:C[OURS],w:3,area:1},{n:MKT,v:b,c:C[MKT]}],h:innerWidth<760?260:370,top:26,zero:!range||range>36,flags:innerWidth<760?[]:flags,fmt:inr,fmtAxis:short,label:"Growth of one lakh rupees"});
 view.querySelectorAll("[data-m]").forEach(q=>q.onclick=()=>{range=+q.dataset.m||null;show(0)})}

const st={amt:100000,start:Math.min(Math.max(T[0],Date.UTC(2018,0,1)/DAY),addM(T[N-1],-12)<T[0]?T[0]:addM(T[N-1],-12))};
function invest(){const i0=at(st.start),A=st.amt,k=T.slice(i0),e=k.length-1,vals={},long=addM(T[i0],12);
 [...LINES,IDX].forEach(n=>{const g=D.gross[n];vals[n]=k.map((d,i)=>{if(!g)return A*V[n][i0+i]/V[n][i0];const x=g[i0+i]/g[i0];return A*(x>1?x-(x-1)*D.tax[d>long?0:1]:x)})});
 return{k,vals,A,e,years:(k[e]-k[0])/365.25}}
// Same formulas as ratios() in portfolio_data.py: weekly values, compared with Nifty 500. From T[0] they give the same figures.
function figures(r){const W=D.weeksPerYear,rf=D.riskFree/W,pick=[0];let w=0;r.k.forEach((d,i)=>{while(w<D.weeks.length&&D.weeks[w]<d)w++;if(i&&D.weeks[w]==d)pick.push(i)});
 const mean=a=>a.reduce((s,v)=>s+v,0)/a.length,cov=(a,b)=>{const p=mean(a),q=mean(b);return a.reduce((s,v,i)=>s+(v-p)*(b[i]-q),0)/(a.length-1)},ret=n=>{const v=pick.map(i=>r.vals[n][i]);return v.slice(1).map((x,i)=>x/v[i]-1)},b=ret(MKT);
 return COMPARE.map(n=>{const q=ret(n),v=pick.map(i=>r.vals[n][i]),end=r.vals[n][r.e],vol=Math.sqrt(cov(q,q)*W),over=mean(q)*W-D.riskFree;let top=r.A,worst=0;for(const x of v){top=Math.max(top,x);worst=Math.min(worst,x/top-1)}
  const cagr=(end/r.A)**(1/r.years)-1,beta=cov(q,b)/cov(b,b),gap=q.map((x,i)=>x-b[i]),me=n==MKT,down=Math.sqrt(mean(q.map(x=>Math.min(x-rf,0)**2))*W);
  const o={n,end,cagr,total:end/r.A-1,vol,worst,alpha:me?null:(mean(q)-rf-beta*(mean(b)-rf))*W,beta,sharpe:over/vol,sortino:over/down,calmar:cagr/-worst,ir:me?null:mean(gap)*W/Math.sqrt(cov(gap,gap)*W)};
  if(r.k[r.e]-r.k[0]<365)for(const x of ["cagr","vol","alpha","beta","sharpe","sortino","calmar","ir"])o[x]=null;return o})}
function machine(){const months=[];for(let m=0;;m++){const d=dt(T[0]),q=Date.UTC(d.getUTCFullYear(),d.getUTCMonth()+m,1)/DAY;if(q>T[N-1]-30)break;months.push(Math.max(q,T[0]))}
 view.innerHTML=`<div class="top"><div><h1 id="tmh"></h1><p class="sub" id="tms"></p></div></div><div class="panel"><div class="ctl"><label>Amount (₹)<input type="number" id="amt" min="500" max="1000000000" step="500"></label><label>Start date<input type="date" id="sd" min="${iso(T[0])}" max="${iso(T[N-2])}"></label></div>
 <label for="sl">Drag to go back in time</label><input type="range" id="sl" min="0" max="${months.length-1}"><div class="ends"><span>${mon(months[0])}</span><span>${mon(months[months.length-1])}</span></div></div>
 <div class="grid g2"><div class="panel">${key([OURS,MKT,"Money put in"])}<div class="chart" id="tmc"></div><p class="sub" id="low" style="font-size:15px"></p><button class="act" id="csv">Download daily values (CSV)</button></div><div class="panel"><h2>Same money, other choices</h2><p class="sub">Value on ${fd(T[N-1])}</p><div class="bars" id="cmp"></div></div></div>
 <div class="panel" style="margin-top:16px"><h2>All lines compared</h2><p class="sub" id="ah" style="margin-bottom:10px"></p>${key(COMPARE)}<div class="chart" id="ac"></div><div class="scroll" style="margin-top:14px"><table class="cmp" id="at"></table></div>
 <p class="sub" style="font-size:14px;margin-top:12px"><span id="an"></span>Index only uses the same weights and dates, but buys the Nifty 100, Midcap 100 and Smallcap 100 indices (dividends included) and gold instead of funds. The Nifty 500, Nifty 100, Midcap 100 and Smallcap 100 lines put all the money in that one index on the first day and hold it. ${D.taxText}, on the day of the sale. Every line shows what is left after tax if all of it is sold on that day.</p></div>`;
 const upd=src=>{redraw=[];const r=invest(),end=r.vals[OURS][r.e],rt=r.years*365.25<365?null:(end/r.A)**(1/r.years)-1;
  if(src!="amt")$("#amt").value=r.A;if(src!="sd")$("#sd").value=iso(st.start);if(src!="sl"){let j=0;while(j<months.length-1&&months[j+1]<=st.start)j++;$("#sl").value=j}
  $("#sl").setAttribute("aria-valuetext",fd(st.start));$("#tmh").textContent=`${inr(r.A)} would be ${inr(end)} today`.replace("today","now");
  const two=r.vals[OURS].findIndex(v=>v>=2*r.A),more=two>0?` It doubled on ${fd(r.k[two])}, after ${((r.k[two]-r.k[0])/365).toFixed(1)} years.`:" It has not doubled yet.";
  $("#tms").textContent=`Back-tested. Invested on ${fd(r.k[0])}. ${rt==null?`Change so far: ${pc(end/r.A-1,1)}.`:`That is ${pc(rt)} per year.`}${more}`;
  let lo=0,li=0;r.vals[OURS].forEach((v,i)=>{const q=v/r.A-1;if(q<lo){lo=q;li=i}});$("#low").textContent=lo<0?`At its lowest, on ${fd(r.k[li])}, it was ${pc(-lo)} below the money put in.`:"It was never below the money put in.";
  lines($("#tmc"),{days:r.k,series:[{n:OURS,v:r.vals[OURS],c:C[OURS],w:3,area:1},{n:MKT,v:r.vals[MKT],c:C[MKT]},{n:"Money put in",v:r.k.map(()=>r.A),c:"#cbd6ee",w:1.5,dash:1}],h:300,zero:1,fmt:inr,fmtAxis:short,label:"Value of your investment"});
  const o=LINES.map(n=>[n,r.vals[n][r.e]]).sort((a,b)=>b[1]-a[1]),mx=o[0][1];$("#cmp").innerHTML=o.map(([n,v])=>`<span>${n}</span><div><i style="width:${v/mx*52}%;background:${C[n]}"></i><b>${inr(v)}</b></div>`).join("");
  $("#ah").textContent=`${inr(r.A)} invested on ${fd(r.k[0])}, valued on ${fd(r.k[r.e])}.`;$("#an").textContent=r.years*365.25<365?"Yearly figures and ratios are shown after 1 year. ":"";
  lines($("#ac"),{days:r.k,series:COMPARE.map((n,i)=>({n,v:r.vals[n],c:C[n],w:i?2:3})),h:innerWidth<760?280:380,zero:1,fmt:inr,fmtAxis:short,label:"Value of every line"});
  const num=v=>v==null||!isFinite(v)?"–":v.toFixed(2).replace("-","−");$("#at").innerHTML=`<tr>${["","Final value","CAGR","Total return","Volatility","Biggest fall","Alpha","Beta","Sharpe","Sortino","Calmar","Information ratio"].map(x=>`<th>${x}</th>`).join("")}</tr>`+figures(r).map(f=>`<tr><td><b style="display:inline-block;width:11px;height:11px;border-radius:3px;background:${C[f.n]};margin-right:8px"></b>${f.n}</td><td><b>${inr(f.end)}</b></td>${[f.cagr,f.total,f.vol,f.worst].map(v=>`<td>${pc(v)}</td>`).join("")}<td>${pc(f.alpha,1)}</td>${[f.beta,f.sharpe,f.sortino,f.calmar,f.ir].map(v=>`<td>${num(v)}</td>`).join("")}</tr>`).join("");
  $("#csv").onclick=()=>{const t="Date,Money put in,"+LINES.join(",")+"\n"+r.k.map((d,i)=>[iso(d),r.A,...LINES.map(n=>r.vals[n][i].toFixed(2))].join(",")).join("\n")+"\n\n"+D.about.map(x=>`"${x.replace(/"/g,'""')}"`).join("\n"),u=document.createElement("a");u.href=URL.createObjectURL(new Blob(["\ufeff"+t],{type:"text/csv"}));u.download="investment_daily_values.csv";u.click()};fit()};
 $("#amt").oninput=e=>{const v=+e.target.value;if(v>=500&&v<=1e9){st.amt=v;upd("amt")}};$("#amt").onblur=()=>upd();$("#sd").onchange=e=>{const k=Date.parse(e.target.value)/DAY;if(k>=T[0]&&k<=T[N-2]){st.start=k;upd("sd")}else upd()};$("#sl").oninput=e=>{st.start=months[e.target.value];upd("sl")};upd()}

const wm={year:null,on:[OURS,MKT]};
// One worm: every line starts at 0% at the last weekly value before the year. Year ends are weekly values too, so a year ends on the same figure as on the Returns tab.
function worm(y){const w=D.weeks,yr=d=>dt(d).getUTCFullYear();let a=0,b=N-1;if(y){const i=w.findIndex(d=>yr(d)==y);let j=i;while(j+1<w.length&&yr(w[j+1])==y)j++;a=i?at(w[i-1]):0;b=at(w[j])}
 const k=T.slice(a,b+1),get=n=>V[n].slice(a,b+1).map(v=>v/V[n][a]-1);return{k,get}}
function mini(y){const r=worm(y),s=[r.get(MKT),r.get(OURS)],all=[0,...s[0],...s[1]],hi=Math.max(...all),lo=Math.min(...all),n=r.k.length,Y=v=>3+(hi-v)/(hi-lo||1)*44,line=(v,c,w)=>`<path d="${v.map((q,i)=>(i?"L":"M")+(i/(n-1||1)*120).toFixed(1)+" "+Y(q).toFixed(1)).join("")}" fill="none" stroke="${c}" stroke-width="${w}" vector-effect="non-scaling-stroke"/>`,gap=s[1][n-1]-s[0][n-1];
 return`<button class="worm" data-y="${y}" title="${y}: portfolio ${pc(s[1][n-1],1)}, Nifty 500 ${pc(s[0][n-1],1)}"><div><b>${y}</b><span style="color:${gap>0?"var(--up)":"var(--down)"}">${pts(gap)}</span></div><svg viewBox="0 0 120 50" height="50" preserveAspectRatio="none" aria-hidden="true"><line x1="0" x2="120" y1="${Y(0)}" y2="${Y(0)}" stroke="#31497d" vector-effect="non-scaling-stroke"/>${line(s[0],C[MKT],1.5)}${line(s[1],C[OURS],2)}</svg></button>`}
const pts=x=>{const t=(x*100).toFixed(1);return(x>0&&t!="0.0"?"+":"")+(t=="-0.0"?"0.0":t).replace("-","−")};
function worms(){const ys=D.years.map(r=>r[0]).reverse();if(wm.year==null)wm.year=ys.find(y=>worm(y).k.length>40)||"";
 view.innerHTML=`<div class="top"><div><h1 id="wh"></h1><p class="sub" id="ws"></p></div><div class="seg"><button id="wa">All years</button></div></div>
 <div class="panel"><div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px" role="group" aria-label="Lines to show">${[...COMPARE,"Gold"].map(n=>`<button class="pick" data-n="${n}"><b style="background:${C[n]}"></b>${n}</button>`).join("")}</div><div class="chart" id="wc"></div><p class="sub" style="font-size:14px;margin-top:6px">Every line starts at 0%. The line on top is ahead. Press a name to show or hide it.</p></div>
 <div class="panel" style="margin-top:16px"><h2>Lead over Nifty 500</h2><p class="sub" id="wl" style="margin-bottom:8px"></p><div class="chart" id="wg"></div></div>
 <div class="panel" style="margin-top:16px"><h2>The worm of every year</h2><p class="sub">Orange = portfolio, grey = Nifty 500. The number is the lead at the end of the year, in percentage points. Choose a year to see it large.</p><div class="worms">${ys.map(mini).join("")}</div></div>`;
 const go=()=>{redraw=[];const r=worm(wm.year),e=r.k.length-1,a=r.get(OURS),b=r.get(MKT),gap=a.map((v,i)=>v-b[i]),end=gap[e],front=gap.slice(1).filter(v=>v>0).length,when=wm.year||`${dt(T[0]).getUTCFullYear()} to ${dt(T[N-1]).getUTCFullYear()}`;
  $("#wh").textContent=`${when}: ${pts(Math.abs(end)).replace("+","")} points ${end>=0?"ahead of":"behind"} Nifty 500`;
  $("#ws").textContent=`Back-tested, ${fd(r.k[0])} to ${fd(r.k[e])}. Portfolio ${pc(a[e],1)}, Nifty 500 ${pc(b[e],1)}. After tax on gains.`;
  let hi=0,lo=0;gap.forEach((v,i)=>{if(v>gap[hi])hi=i;if(v<gap[lo])lo=i});$("#wl").textContent=`Portfolio return minus Nifty 500 return so far, in percentage points. In front on ${front} of ${e} trading days.`+(gap[hi]>0?` Best: ${pts(gap[hi])} on ${fd(r.k[hi])}.`:"")+(gap[lo]<0?` Worst: ${pts(gap[lo])} on ${fd(r.k[lo])}.`:"");
  const ax=x=>Math.round(x*1000)/10+"%";
  lines($("#wc"),{days:r.k,series:[...COMPARE,"Gold"].filter(n=>wm.on.includes(n)).map(n=>({n,v:r.get(n),c:C[n],w:n==OURS?3:2})),h:innerWidth<760?280:380,zero:1,fmt:x=>pc(x,1),fmtAxis:ax,label:"Return so far of every line"});
  lines($("#wg"),{days:r.k,series:[{n:"Lead",v:gap,c:C[OURS],w:2,area:1}],h:220,zero:1,fmt:x=>pts(x)+" points",fmtAxis:x=>Math.round(x*1000)/10,label:"Lead over Nifty 500"});
  view.querySelectorAll(".worm").forEach(q=>q.setAttribute("aria-pressed",q.dataset.y==wm.year));view.querySelectorAll(".pick").forEach(q=>q.setAttribute("aria-pressed",wm.on.includes(q.dataset.n)));$("#wa").setAttribute("aria-pressed",!wm.year);fit()};
 view.querySelectorAll(".worm").forEach(q=>q.onclick=()=>{wm.year=+q.dataset.y;go();$("#wh").scrollIntoView({block:"nearest"})});$("#wa").onclick=()=>{wm.year="";go()};
 view.querySelectorAll(".pick").forEach(q=>q.onclick=()=>{const n=q.dataset.n,on=wm.on.includes(n);if(on&&wm.on.length==1)return;wm.on=on?wm.on.filter(x=>x!=n):[...wm.on,n];go()});go()}

const rv={per:"month",what:"abs"};
// Every month or quarter: [year, place in the year, portfolio, Nifty 500]. A quarter is its months compounded.
function periods(){if(rv.per=="month")return D.months.map(r=>[r[0],r[1]-1,r[2],r[3]]);const o=[];D.months.forEach(r=>{const q=Math.floor((r[1]-1)/3);let c=o[o.length-1];if(!c||c[0]!=r[0]||c[1]!=q)o.push(c=[r[0],q,0,0]);c[2]=(1+c[2])*(1+r[2])-1;c[3]=(1+c[3])*(1+r[3])-1});return o}
function heat(){const month=rv.per=="month",alpha=rv.what=="alpha",rows=periods(),val=(a,b)=>alpha?a-b:a,edge=(month?.1:.2)*(alpha?.5:1),f1=v=>{const t=(v*100).toFixed(1);return(t=="-0.0"?"0.0":t).replace("-","−")};
 const col=v=>{const t=Math.min(1,Math.abs(v)/edge)**.8,a=[32,55,104],b=v<0?[184,50,82]:[15,128,112];return`rgb(${a.map((q,i)=>Math.round(q+(b[i]-q)*t))})`},names=month?["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]:["Jan–Mar","Apr–Jun","Jul–Sep","Oct–Dec"],cell={};rows.forEach(r=>cell[r[0]+"-"+r[1]]=r);
 const good=rows.filter(r=>val(r[2],r[3])>0).length;$("#rh").textContent=alpha?`Beat Nifty 500 TRI in ${good} of ${rows.length} ${rv.per}s`:`${good} of ${rows.length} ${rv.per}s ended higher`;
 $("#hh").textContent=`Every ${rv.per}: ${alpha?"alpha over Nifty 500 TRI":"absolute return of the portfolio"}`;
 $("#ht").innerHTML=`<tr><th></th>${names.map(m=>`<th>${m}</th>`).join("")}<th>Year</th></tr>`+[...D.years].reverse().map(y=>`<tr><th>${y[0]}</th>${names.map((m,i)=>{const r=cell[y[0]+"-"+i];if(!r)return"<td></td>";const v=val(r[2],r[3]);return`<td title="${m} ${y[0]}: portfolio ${pc(r[2],1)}, Nifty 500 TRI ${pc(r[3],1)}, alpha ${f1(r[2]-r[3])} points" style="background:${col(v)}">${f1(v)}</td>`}).join("")}<td class="y">${alpha?(y[1]>y[2]?"+":"")+f1(y[1]-y[2]):pc(y[1],1)}</td></tr>`).join("");
 $("#ht").style.minWidth=month?"":"0";$("#hn").textContent=alpha?`Alpha = portfolio return minus Nifty 500 TRI return in the same ${rv.per}, in percentage points, from weekly values. Green = ahead of Nifty 500 TRI, red = behind. The yearly alpha in "All the figures" also adjusts for risk (beta), so it is a different number.`:"All figures in %, from weekly values. Green = gain, red = loss.";
 view.querySelectorAll("[data-rv]").forEach(q=>q.setAttribute("aria-pressed",rv[q.dataset.rv]==q.dataset.v));fit()}
function returns(){const sw=(k,label,o)=>`<div class="seg" role="group" aria-label="${label}" style="background:var(--bg)">${o.map(([v,t])=>`<button data-rv="${k}" data-v="${v}">${t}</button>`).join("")}</div>`;
 view.innerHTML=`<div class="top"><div><h1 id="rh"></h1><p class="sub">Back-tested returns up to ${fd(T[N-1])}. After tax on gains. Costs are not deducted.</p></div></div>
 <div class="panel"><div style="display:flex;flex-wrap:wrap;gap:10px 16px;margin-bottom:14px">${sw("per","Period",[["month","Month"],["quarter","Quarter"]])}${sw("what","Figure",[["abs","Absolute return"],["alpha","Alpha over Nifty 500 TRI"]])}</div><h2 id="hh"></h2><div class="scroll" style="margin-top:8px"><table class="heat" id="ht"></table></div><p class="sub" id="hn" style="font-size:14px"></p></div>
 <div class="panel" style="margin-top:16px"><h2>Year by year against Nifty 500</h2>${key([OURS,MKT])}<div class="chart" id="yc"></div></div>
 <div class="grid g11"><div class="panel"><h2>Returns to date</h2><p class="sub">Longer than 1 year = per year</p><table><tr><th>Period</th><th>Portfolio</th><th>Nifty 500</th></tr>${D.trailing.map(r=>`<tr><td>${r[0]}</td><td><b>${pc(r[1],1)}</b></td><td>${pc(r[2],1)}</td></tr>`).join("")}</table></div>
 <div class="panel"><h2>Does holding longer help?</h2><p class="sub">Return per year, for every possible start day</p><table><tr><th>Held for</th><th>Worst</th><th>Average</th><th>Best</th><th>Made money</th></tr>${D.rolling.map(r=>`<tr><td>${r[0]} year${r[0]>1?"s":""}</td><td>${pc(r[1],1)}</td><td><b>${pc(r[2],1)}</b></td><td>${pc(r[3],1)}</td><td>${Math.floor(r[4]*100)}%</td></tr>`).join("")}</table></div></div>
 <div class="panel" style="margin-top:16px"><h2>All the figures</h2><p class="sub">${inr(1e5)} invested on ${fd(T[0])}. Index only = the same weights and dates, with indices and gold instead of funds.</p><div class="scroll"><table><tr><th></th>${["Final value","Per year","Total return","Volatility","Biggest fall","Alpha","Beta","Sharpe","Sortino","Calmar","Information ratio"].map(x=>`<th>${x}</th>`).join("")}</tr>${D.stats.map(r=>`<tr><td>${r[0]}</td><td><b>${inr(r[1])}</b></td>${r.slice(2,7).map((v,i)=>`<td>${pc(v,i==4)}</td>`).join("")}${r.slice(7).map(v=>`<td>${v==null?"–":v.toFixed(2).replace("-","−")}</td>`).join("")}</tr>`).join("")}</table></div></div>`;
 view.querySelectorAll("[data-rv]").forEach(q=>q.onclick=()=>{rv[q.dataset.rv]=q.dataset.v;heat()});heat();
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

const TABS=[["Overview",overview],["Time machine",machine],["Worm graph",worms],["Returns",returns],["Doubling",doubling],["Funds held",funds]];let now=0;
function fit(){try{const f=window.frameElement;if(f)f.style.height=Math.ceil($(".app").getBoundingClientRect().height)+8+"px"}catch(e){}}
function show(i){now=i;redraw=[];document.querySelectorAll("nav button").forEach((b,j)=>{b.setAttribute("aria-selected",i==j);b.tabIndex=i==j?0:-1});TABS[i][1]();fit()}
$("nav").innerHTML=TABS.map(t=>`<button role="tab">${t[0]}</button>`).join("");const btn=[...document.querySelectorAll("nav button")];btn.forEach((b,i)=>{b.onclick=()=>show(i);b.onkeydown=e=>{const k={ArrowDown:1,ArrowRight:1,ArrowUp:-1,ArrowLeft:-1}[e.key];if(e.key=="Enter"||e.key==" "){e.preventDefault();show(i)}if(k){e.preventDefault();const j=(i+k+btn.length)%btn.length;show(j);btn[j].focus()}}});
$("#asof").textContent=`Prices up to ${fd(T[N-1])}`;$("#about").innerHTML=D.about.map(x=>`<p>${x}</p>`).join("");if(D.warning)$("#warn").innerHTML=`<div class="warn">${D.warning}</div>`;
let W0=0;new ResizeObserver(()=>{const w=$("main").clientWidth;if(w!=W0){W0=w;redraw.forEach(f=>f())}fit()}).observe($(".app"));show(0);if(document.fonts)document.fonts.ready.then(fit);
</script></body></html>'''

main()