"""MF strategy engine: CAP allocation (Signal Dashboard) + zone-based scheme picking (IR sheets).

Every year on the anniversary of the start date:
  1. CAP weights  - the Signal Dashboard's Overweight / Moderate / Underweight weights for
                    Nifty (-> Large Cap), Midcap (-> Mid Cap) and Smallcap (-> Small Cap).
  2. Scheme zone  - every scheme of each CAP is placed in a zone = (σ bucket, IR bucket):
                      IR = the scheme's Information ratio on that date (column K of its IR sheet)
                      σ  = standard deviation of the scheme's IR (same as "Scheme σ" in your Excel)
  3. Picking      - schemes in the CAP's allowed zones are bought, priority 1 zones first.
                    If no scheme is in a zone, the mf_page rule is used instead: rank by
                    z = (IR - own mean) / own σ, most negative first.
  4. Money        - the portfolio value is split by CAP weight, then equally across the picks,
                    bought at that day's NAV and held for one year.
Data comes live from the same Google Sheets as mf_page.py (IR_WORKBOOKS above); nothing to upload.
"""
from __future__ import annotations

import csv
import io
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests


# IR Google Sheets: one workbook per CAP, one tab per scheme (copied from src/ir_sheets.py)
IR_WORKBOOKS = {
    "Large Cap": {
        "sheet_id": "1MnLzb5eDGIBjbFJX0miM3JNLREbPI_FYE_SWvltvwSo",
        "summary_gid": 593803181,
        "tabs": {
            "Aditya Birla SL (103174)": 523083510,
            "Axis (112277)": 318857083,
            "Bajaj Finserv (152780)": 1402946012,
            "Bandhan (108799)": 1169206426,
            "Bank of India (148982)": 1826757585,
            "Baroda BNP Paribas (150185)": 578391602,
            "Canara Robeco (113221)": 1072108073,
            "DSP (101635)": 598764059,
            "Edelweiss (111940)": 1482103693,
            "Franklin India (100471)": 774997418,
            "Groww (116547)": 1817792092,
            "HDFC (102000)": 467398269,
            "HSBC (101594)": 1403832439,
            "ICICI Prudential (108466)": 966519583,
            "Invesco India (112098)": 866628440,
            "ITI (148351)": 1700264911,
            "JioBlackRock (154632)": 1229876564,
            "JM (100219)": 1585711810,
            "Kotak (114458)": 740544918,
            "LIC MF (106871)": 541218106,
            "Mahindra Manulife (146551)": 1421680980,
            "Mirae Asset (107578)": 1439297383,
            "Motilal Oswal (152352)": 1890196152,
            "Nippon India (106235)": 416492927,
            "Parag Parikh (154154)": 1945331854,
            "PGIM India (138308)": 1317520898,
            "Quant (150441)": 1475335591,
            "Samco (153238)": 604902271,
            "SBI (103504)": 471104389,
            "Sundaram (148504)": 692711502,
            "Tata (100475)": 1058007915,
            "Taurus (101209)": 1935465035,
            "Union (141247)": 277455624,
            "UTI (100651)": 1009573446,
            "WhiteOak Capital (150799)": 693309949,
        },
    },
    "Mid Cap": {
        "sheet_id": "15cE2IYuVVtSyrqzM3H0OOOh3aF3ZpBE7iycvCt83hg4",
        "summary_gid": 978303715,
        "tabs": {
            "Aditya Birla SL (101592)": 857700589,
            "Axis (114564)": 1420047812,
            "Bandhan (150402)": 180084218,
            "Bank of India (153726)": 182049373,
            "Baroda BNP Paribas (150209)": 123165549,
            "Canara Robeco (150816)": 450671161,
            "DSP (104481)": 1153266555,
            "Edelweiss (140225)": 1439339526,
            "Franklin India (100473)": 1366113624,
            "HDFC (105758)": 1409825837,
            "Helios (153327)": 938096459,
            "HSBC (151034)": 86847357,
            "ICICI Prudential (102528)": 25805726,
            "Invesco India (105503)": 1966204107,
            "ITI (148732)": 706632053,
            "JM (150812)": 1218261623,
            "Kotak (104908)": 1816109093,
            "LIC MF (152001)": 1793708974,
            "Mahindra Manulife (142109)": 734025138,
            "Mirae Asset (147479)": 706547345,
            "Motilal Oswal (127039)": 117913693,
            "Nippon India (100377)": 2009709051,
            "PGIM India (125305)": 1492514439,
            "Quant (101065)": 2050894225,
            "Samco (154115)": 1523708084,
            "SBI (102941)": 377722109,
            "Sundaram (101539)": 1144648214,
            "Tata (102328)": 107073353,
            "Taurus (100477)": 926992726,
            "The Wealth Company (154479)": 648631417,
            "TrustMF (154211)": 1495684236,
            "Union (148071)": 1379045112,
            "UTI (102394)": 495805911,
            "WhiteOak Capital (150583)": 1218090553,
        },
    },
    "Small Cap": {
        "sheet_id": "1spZnzMVatcp-caOt0SJCCxCMw-rta8gpmHXQpoF951g",
        "summary_gid": 815570955,
        "tabs": {
            "Abakkus (154214)": 1945977254,
            "Aditya Birla SL (105804)": 1363450315,
            "Axis (125350)": 913921535,
            "Bajaj Finserv (153609)": 1931240714,
            "Bandhan (147944)": 871878992,
            "Bank of India (145677)": 1676276368,
            "Baroda BNP Paribas (152130)": 97323321,
            "Canara Robeco (146127)": 1426092506,
            "Carnelian (154785)": 1337398712,
            "DSP (105989)": 317744948,
            "Edelweiss (146193)": 956443004,
            "Franklin India (103360)": 1565735585,
            "Groww (154102)": 692727414,
            "HDFC (130502)": 1219719345,
            "Helios (153909)": 1134951293,
            "HSBC (151133)": 1771937347,
            "ICICI Prudential (106823)": 438214242,
            "Invesco India (145139)": 2006372656,
            "ITI (147920)": 1212145561,
            "JM (152612)": 883281057,
            "Kotak (102875)": 71473774,
            "LIC MF (152003)": 1293788902,
            "Mahindra Manulife (150912)": 2064051742,
            "Mirae Asset (153198)": 1143459455,
            "Motilal Oswal (152232)": 403094972,
            "Nippon India (113177)": 1146335599,
            "PGIM India (149020)": 388172965,
            "Quant (100177)": 1454293511,
            "Quantum (152108)": 1120671331,
            "Samco (153869)": 1469586120,
            "SBI (125494)": 1238948536,
            "Sundaram (100795)": 2144372558,
            "Tata (145208)": 1003660589,
            "The Wealth Company (154268)": 1879529475,
            "TrustMF (152940)": 40109090,
            "Union (129647)": 1965039801,
            "UTI (148617)": 1360781441,
        },
    },
}


CAPS = ["Large Cap", "Mid Cap", "Small Cap"]
INDEX_OF_CAP = {"Large Cap": "Nifty", "Mid Cap": "Midcap", "Small Cap": "Smallcap"}

# ---------------------------------------------------------------------------------------------
# Zones (from your pivot tables). (σ bucket, IR bucket, priority) - priority 1 is bought first.
# ---------------------------------------------------------------------------------------------
IR_EDGES = [-np.inf, -100, -75, -50, -25, 0, 25, 50, 75, 100, np.inf]
IR_LABELS = ["< -100", "-100 - -75", "-75 - -50", "-50 - -25", "-25 - 0",
             "0 - 25", "25 - 50", "50 - 75", "75 - 100", "> 100"]
SIGMA_EDGES = {
    "Large Cap": [-np.inf, 30, 35, 40, 45, np.inf],
    "Mid Cap": [-np.inf, 35, 40, 45, 50, 55, 60, 65, 70, np.inf],
    "Small Cap": [-np.inf, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, np.inf],
}
ZONES = {
    "Large Cap": [
        ("40 - 45", "25 - 50", 1), ("40 - 45", "50 - 75", 1),
        ("> 45", "25 - 50", 1), ("> 45", "50 - 75", 1),
        ("> 45", "-100 - -75", 2), ("> 45", "-75 - -50", 2),
        ("35 - 40", "25 - 50", 2), ("< 30", "50 - 75", 2),
    ],
    "Mid Cap": [
        ("35 - 40", "< -100", 1), ("40 - 45", "< -100", 1),
        ("35 - 40", "-50 - -25", 2), ("40 - 45", "-100 - -75", 2),
        ("50 - 55", "-75 - -50", 2), ("55 - 60", "-100 - -75", 2),
    ],
    "Small Cap": [
        ("45 - 50", "-100 - -75", 1), ("45 - 50", "-75 - -50", 1),
        ("45 - 50", "-25 - 0", 1), ("45 - 50", "0 - 25", 1), ("45 - 50", "25 - 50", 1),
        ("65 - 70", "75 - 100", 1), ("65 - 70", "> 100", 1),
        ("60 - 65", "< -100", 2), ("65 - 70", "< -100", 2),
        ("65 - 70", "25 - 50", 2), ("45 - 50", "50 - 75", 2),
    ],
}
MIN_IR_POINTS = 120      # a scheme needs this many IR values before the date to be considered
STALE_DAYS = 10          # last IR must be within this many days of the date


def _labels(edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        out.append(f"< {hi:g}" if np.isinf(lo) else f"> {lo:g}" if np.isinf(hi) else f"{lo:g} - {hi:g}")
    return out


def bucket(value: float, edges: list, labels: list) -> str:
    if pd.isna(value):
        return "—"
    i = int(np.searchsorted(edges, value, side="right")) - 1
    return labels[min(max(i, 0), len(labels) - 1)]


# ---------------------------------------------------------------------------------------------
# Data: IR sheets (same source and method as mf_page.py)
# ---------------------------------------------------------------------------------------------
CACHE_DIR = os.path.join(tempfile.gettempdir(), "index_bt_mf_cache")
CACHE_HOURS = 6
WORKERS = 16


def _ragged_csv(text: str) -> pd.DataFrame:
    rows = list(csv.reader(io.StringIO(text)))
    width = max((len(r) for r in rows), default=0)
    return pd.DataFrame([r + [""] * (width - len(r)) for r in rows], dtype=str)


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")


def _dates(col: pd.Series) -> pd.Series:
    txt = col.astype(str).str.strip()
    filled = txt[txt.ne("") & txt.ne("nan")]
    for fmt in ("%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y", "%d %b %Y", "%m/%d/%Y"):
        d = pd.to_datetime(txt, format=fmt, errors="coerce")
        if len(filled) and d.notna().sum() >= 0.99 * len(filled):
            return d
    return pd.to_datetime(txt, errors="coerce", dayfirst=True)


def _get(url: str) -> str:
    r = requests.get(url, timeout=(6, 60), headers={"User-Agent": "Mozilla/5.0"})
    if r.status_code != 200 or "text/html" in r.headers.get("Content-Type", ""):
        raise ValueError(f"HTTP {r.status_code} (sheet must be 'Anyone with the link → Viewer')")
    return r.text


def download_tab(sheet_id: str, gid: int) -> pd.DataFrame:
    """Date, NAV (col B), Nifty (col C), IR (col K) of one scheme tab."""
    q = requests.utils.quote("select A,B,C,K")
    try:
        raw = _ragged_csv(_get(f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq"
                               f"?tqx=out:csv&gid={gid}&tq={q}"))
        cols = [0, 1, 2, 3]
    except Exception:                                                     # noqa: BLE001
        raw = _ragged_csv(_get(f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}"))
        cols = [0, 1, 2, 10]
    if raw.shape[1] <= max(cols):
        raise ValueError("tab has too few columns")
    df = pd.DataFrame({"Date": _dates(raw.iloc[:, cols[0]]), "NAV": _num(raw.iloc[:, cols[1]]),
                       "Nifty": _num(raw.iloc[:, cols[2]]), "IR": _num(raw.iloc[:, cols[3]])})
    df = df.dropna(subset=["Date"]).dropna(subset=["NAV"])
    df = df.drop_duplicates("Date", keep="last").set_index("Date").sort_index()
    if len(df) < 50:
        raise ValueError("almost no rows")
    return df


def load_category(cap: str, force: bool = False) -> tuple[dict, dict]:
    """({scheme: DataFrame}, {scheme: error}). Kept on disk for CACHE_HOURS."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{cap.replace(' ', '_')}.pkl")
    if not force and os.path.exists(path) and (time.time() - os.path.getmtime(path)) < CACHE_HOURS * 3600:
        return pd.read_pickle(path)
    wb = IR_WORKBOOKS[cap]
    jobs = list(wb["tabs"].items())

    def one(job):
        tab, gid = job
        try:
            return tab, download_tab(wb["sheet_id"], gid)
        except Exception as e:                                            # noqa: BLE001
            return tab, str(e)[:120]

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        got = list(pool.map(one, jobs))
    frames = {t: r for t, r in got if isinstance(r, pd.DataFrame)}
    errors = {t: r for t, r in got if not isinstance(r, pd.DataFrame)}
    if frames:
        pd.to_pickle((frames, errors), path)
    elif os.path.exists(path):                                           # offline: last good copy
        return pd.read_pickle(path)
    return frames, errors


def short_name(tab: str) -> str:
    return tab.split(" (")[0]


# ---------------------------------------------------------------------------------------------
# Yearly CAP allocation (Signal Dashboard rules, dashboard.py)
# ---------------------------------------------------------------------------------------------
def cap_allocation(start: pd.Timestamp, end: pd.Timestamp, hindsight: bool,
                   window_days: int = 30, min_signals: int = 3) -> list[dict]:
    """[{date, weights {cap: w}, ratings {cap: str}, basis}] one per anniversary from start to end.
    hindsight=False forces the plain signal rule (no 1-year-forward returns)."""
    import dashboard
    from common import build_ratio, load_index, make_signal

    data, closes = {}, {}
    for title, (*_, top, bottom) in dashboard.RATIOS.items():
        df = build_ratio(top, bottom)
        df["Signal"] = make_signal(df, title)
        data[title] = df
    for name, gid in dashboard.INDEX_GID.items():
        closes[name] = load_index(gid)[["Date", "Close"]]

    rows = dashboard.build_rows(data, closes, start, end, window_days,
                                min_signals if hindsight else 99, 1)
    out = []
    for r in rows:
        if str(r["label"]).startswith("Latest"):
            continue
        if r["ok"]:
            w = {cap: r["weights"][INDEX_OF_CAP[cap]] for cap in CAPS}
            rt = {cap: r["ratings"][INDEX_OF_CAP[cap]] for cap in CAPS}
            basis = r["method"]
        else:
            w, rt, basis = dict.fromkeys(CAPS, 1 / 3), dict.fromkeys(CAPS, "Moderate"), "No signal data: equal"
        out.append({"date": r["day"], "weights": w, "ratings": rt, "basis": basis,
                    "signal_week": r["used"]})
    return out, closes


# ---------------------------------------------------------------------------------------------
# Scheme zones on one date
# ---------------------------------------------------------------------------------------------
def scheme_table(cap: str, frames: dict, day: pd.Timestamp, sigma_mode: str) -> pd.DataFrame:
    """Every scheme of the CAP on `day`: IR, σ, zone, priority, z-rank."""
    s_labels = _labels(SIGMA_EDGES[cap])
    zmap = {(s, r): p for s, r, p in ZONES[cap]}
    rows = []
    for tab, f in frames.items():
        ir_all = f["IR"].dropna()
        ir_then = ir_all[ir_all.index <= day]
        if len(ir_then) < MIN_IR_POINTS or (day - ir_then.index[-1]).days > STALE_DAYS:
            continue
        nav = f["NAV"].dropna()
        nav_then = nav[nav.index <= day]
        if nav_then.empty:
            continue
        hist = ir_then if sigma_mode == "known_then" else ir_all
        mean, sd = float(hist.mean()), float(hist.std())
        ir = float(ir_then.iloc[-1])
        sb, ib = bucket(sd, SIGMA_EDGES[cap], s_labels), bucket(ir, IR_EDGES, IR_LABELS)
        rows.append({"Category": cap, "Scheme": short_name(tab), "Tab": tab, "IR date": ir_then.index[-1],
                     "IR": ir, "Scheme mean": mean, "Scheme σ": sd,
                     "z (σ from own mean)": (ir - mean) / sd if sd else np.nan,
                     "σ bucket": sb, "IR bucket": ib, "Zone priority": zmap.get((sb, ib)),
                     "NAV date": nav_then.index[-1], "NAV": float(nav_then.iloc[-1])})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["Rank (z)"] = df["z (σ from own mean)"].rank(method="min").astype(int)
    return df.sort_values(["Zone priority", "IR"], na_position="last").reset_index(drop=True)


def pick_schemes(table: pd.DataFrame, max_n: int) -> tuple[pd.DataFrame, str]:
    if table.empty:
        return table, "no schemes with data"
    inz = table[table["Zone priority"].notna()].sort_values(["Zone priority", "IR"])
    if len(inz):
        return inz.head(max_n), "zone"
    return table.sort_values("Rank (z)").head(max_n), "no scheme in a zone → top by rank (z)"


# ---------------------------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------------------------
def run(start, end, capital: float, max_n: int, hindsight: bool, sigma_mode: str,
        data: dict | None = None, allocation=None):
    """data: {cap: frames}; allocation: (rows, closes) - both loaded here if not given.
    Returns dict with summary, yearly, holdings, universe, daily, notes."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    data = data or {cap: load_category(cap)[0] for cap in CAPS}
    rows, closes = allocation or cap_allocation(start, end, hindsight)
    if not rows:
        raise ValueError("No rebalance dates between the start and end date.")

    navs = {cap: pd.DataFrame({t: f["NAV"] for t, f in frames.items()}).sort_index().ffill()
            for cap, frames in data.items()}
    nifty = pd.concat([f["Nifty"] for frames in data.values() for f in frames.values()], axis=1) \
        .mean(axis=1).dropna().sort_index()

    value = float(capital)
    yearly, holdings, universe, daily = [], [], [], []
    idx_val = float(capital)
    for i, r in enumerate(rows):
        d0 = r["date"]
        d1 = rows[i + 1]["date"] if i + 1 < len(rows) else end
        if d1 <= d0:
            continue
        start_value = value
        seg_parts, cap_end = [], {}
        for cap in CAPS:
            w = r["weights"][cap]
            amt = start_value * w
            table = scheme_table(cap, data[cap], d0, sigma_mode)
            if not table.empty:
                universe.append(table.assign(**{"Rebalance date": d0}))
            picks, how = pick_schemes(table, max_n)
            nav = navs[cap]
            cap_end[cap] = 0.0
            if picks.empty or amt == 0:
                cap_end[cap] = amt
                seg_parts.append(pd.Series(amt, index=nav.loc[d0:d1].index))
                continue
            each = amt / len(picks)
            seg = None
            for _, p in picks.iterrows():
                n0 = p["NAV"]
                units = each / n0
                path = nav[p["Tab"]].loc[:d1]
                n1 = float(path.dropna().iloc[-1])
                v1 = units * n1
                cap_end[cap] += v1
                s = nav[p["Tab"]].loc[d0:d1].ffill().fillna(n0) * units
                seg = s if seg is None else seg.add(s, fill_value=0)
                holdings.append({
                    "Year": d0.year, "From": d0.date(), "To": d1.date(), "Category": cap,
                    "CAP rating": r["ratings"][cap], "CAP weight": w, "Scheme": p["Scheme"],
                    "Picked by": how, "Zone priority": p["Zone priority"], "σ bucket": p["σ bucket"],
                    "IR bucket": p["IR bucket"], "IR": p["IR"], "Scheme σ": p["Scheme σ"],
                    "Rank (z)": p["Rank (z)"], "Amount invested": each, "Buy NAV": n0, "Units": units,
                    "Sell NAV": n1, "End value": v1, "Return": n1 / n0 - 1,
                    "Weight in portfolio": each / start_value})
            seg_parts.append(seg)
        seg = pd.concat(seg_parts, axis=1).ffill().sum(axis=1)
        daily.append(seg)
        value = sum(cap_end.values())

        # comparisons over the same period
        def ret(s):
            s = s.dropna()
            a, b = s[s.index <= d0], s[s.index <= d1]
            return float(b.iloc[-1] / a.iloc[-1] - 1) if len(a) and len(b) else np.nan
        idx_r = {cap: ret(closes[INDEX_OF_CAP[cap]].set_index("Date")["Close"]) if closes else np.nan
                 for cap in CAPS}
        mix = sum(r["weights"][c] * idx_r[c] for c in CAPS)
        idx_val *= 1 + (mix if pd.notna(mix) else 0)
        yr = {"Year": d0.year, "From": d0.date(), "To": d1.date(), "Basis": r["basis"],
              "Start value": start_value, "End value": value, "Return": value / start_value - 1}
        for c in CAPS:
            yr[f"{c} rating"] = r["ratings"][c]
            yr[f"{c} %"] = r["weights"][c]
            yr[f"{c} schemes"] = ", ".join(h["Scheme"] for h in holdings
                                           if h["From"] == d0.date() and h["Category"] == c)
            yr[f"{c} return"] = cap_end[c] / (start_value * r["weights"][c]) - 1 if r["weights"][c] else np.nan
        yr["Index mix return"] = mix
        yr["Index mix value"] = idx_val
        yr["Nifty 50 return"] = ret(nifty)
        yearly.append(yr)

    daily = pd.concat(daily)
    daily = daily[~daily.index.duplicated(keep="last")].rename("Portfolio value")
    yearly = pd.DataFrame(yearly)
    n50 = nifty.loc[daily.index[0]:daily.index[-1]]
    n50 = (n50 / n50.iloc[0] * capital).reindex(daily.index).ffill() if len(n50) else None
    yrs = (daily.index[-1] - daily.index[0]).days / 365.25
    final = float(daily.iloc[-1])
    n50_final = float(n50.iloc[-1]) if n50 is not None else np.nan
    summary = {
        "Start date": daily.index[0].date(), "End date": daily.index[-1].date(), "Years": yrs,
        "Invested": capital, "Final value": final, "Profit": final - capital,
        "Total return": final / capital - 1,
        "CAGR": (final / capital) ** (1 / yrs) - 1 if yrs > 0 else np.nan,
        "Max drawdown": float((daily / daily.cummax() - 1).min()),
        "Best year": yearly["Return"].max(), "Worst year": yearly["Return"].min(),
        "Nifty 50 final value": n50_final,
        "Nifty 50 CAGR": (n50_final / capital) ** (1 / yrs) - 1 if yrs > 0 and pd.notna(n50_final) else np.nan,
        "Index mix final value": idx_val,
        "Index mix CAGR": (idx_val / capital) ** (1 / yrs) - 1 if yrs > 0 else np.nan,
    }
    daily_df = pd.DataFrame({"Portfolio value": daily})
    if n50 is not None:
        daily_df["Nifty 50 (same ₹)"] = n50
    return {"summary": summary, "yearly": yearly, "holdings": pd.DataFrame(holdings),
            "universe": pd.concat(universe, ignore_index=True) if universe else pd.DataFrame(),
            "daily": daily_df}


# ---------------------------------------------------------------------------------------------
# Excel
# ---------------------------------------------------------------------------------------------
HOW_IT_WORKS = [
    ("1. Dates", "Starting on your start date, the portfolio is rebalanced every year on the same day "
                 "(e.g. 01/04/2018, 01/04/2019 ...) until the end date."),
    ("2. CAP allocation", "On each date the Signal Dashboard rates Nifty / Midcap / Smallcap as Overweight, "
                          "Moderate or Underweight from the three ratio BUY/AVOID signals and gives weights "
                          "50% / 33% / 17%. Nifty → Large Cap funds, Midcap → Mid Cap funds, Smallcap → Small Cap funds."),
    ("3. Scheme data", "Every scheme's NAV (column B) and Information ratio (column K) come from the IR Google "
                       "Sheets used by mf_page.py (IR_WORKBOOKS above)."),
    ("4. Zone", "Zone = (σ bucket, IR bucket). IR = the scheme's IR on the date. σ = standard deviation of "
                "the scheme's IR (as in your daily rank Excel)."),
    ("5. Picking", "Schemes whose zone is in the CAP's zone list are bought, priority 1 first, up to the "
                   "max per CAP. If none is in a zone, the schemes ranked best by z = (IR − own mean) ÷ own σ "
                   "(most negative first, the mf_page rank) are bought."),
    ("6. Money", "Portfolio value × CAP weight is split equally across that CAP's picks, bought at the NAV "
                 "of the date and sold at the NAV of the next date. Everything is then reinvested."),
    ("7. Comparisons", "Nifty 50 = same money in Nifty 50 (column C of the IR sheets). Index mix = same CAP "
                       "weights but in the indices instead of funds: shows what the scheme picking added."),
]


def build_excel(res: dict, settings: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        summ = pd.DataFrame(list(settings.items()) + [("", "")] + list(res["summary"].items()),
                            columns=["Item", "Value"])
        summ.to_excel(xw, sheet_name="Summary", index=False)
        pd.DataFrame(HOW_IT_WORKS + [("Zones", "")] +
                     [(f"{c} P{p}", f"σ {s} & IR {r}") for c in CAPS for s, r, p in ZONES[c]],
                     columns=["Step", "What happens"]).to_excel(xw, sheet_name="How it works", index=False)
        res["yearly"].to_excel(xw, sheet_name="Yearly", index=False)
        res["holdings"].to_excel(xw, sheet_name="Holdings", index=False)
        res["universe"].drop(columns=["Tab"], errors="ignore").to_excel(xw, sheet_name="All schemes on dates", index=False)
        d = res["daily"].copy()
        d.index.name = "Date"
        d.to_excel(xw, sheet_name="Daily value")

        from openpyxl.utils import get_column_letter
        pct_words = ("return", "%", "weight", "cagr", "drawdown", "best year", "worst year")
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            headers = [c.value for c in ws[1]]
            for j, h in enumerate(headers, start=1):
                h_l = str(h).lower()
                width = max(12, min(45, len(str(h)) + 4))
                ws.column_dimensions[get_column_letter(j)].width = 60 if ws.title == "How it works" and j == 2 else width
                fmt = None
                if any(w in h_l for w in pct_words) and "rating" not in h_l and "schemes" not in h_l:
                    fmt = "0.00%"
                elif any(w in h_l for w in ("value", "amount", "invested")):
                    fmt = "#,##0"
                elif "date" in h_l or h_l in ("from", "to"):
                    fmt = "dd-mm-yyyy"
                if fmt:
                    for cell in ws.iter_cols(min_col=j, max_col=j, min_row=2):
                        for c in cell:
                            c.number_format = fmt
        ws = xw.book["Summary"]
        for row in ws.iter_rows(min_row=2):
            k = str(row[0].value or "").lower()
            if any(w in k for w in ("return", "cagr", "drawdown", "year")) and "years" != k:
                row[1].number_format = "0.00%"
            elif any(w in k for w in ("value", "invested", "profit")):
                row[1].number_format = "₹#,##0"
    return buf.getvalue()