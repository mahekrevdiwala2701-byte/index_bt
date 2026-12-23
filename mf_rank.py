"""Tab: MF Daily Rank. Excel with the rank, zone and BUY signal of every scheme on every weekday.

Same logic as "Download daily Excel" on the MF page of BackTesting_Strategies:
  z     = (IR on the day - the scheme's own mean IR) / the scheme's own SD of IR
  Rank  = lowest z first (rank 1 = furthest below its own mean), within Large / Mid / Small Cap
  BUY   = first day the IR falls below mean - 1, 2 or 3 SD; it can fire again only after the IR
          has been back at / above the mean
  1Y/2Y = return over the next 1 / 2 years, scheme vs index (blank if that day hasn't come yet)

Everything is read from the files written by p2.py: data_ir/ (IR, index close) and data_regular/ (NAV).
"""
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
IR_DIR = ROOT / "data_ir"
NAV_DIR = ROOT / "data_regular"
SUMMARY = IR_DIR / "ir_summary.csv"

SHORT = {"Large Cap": "LC", "Mid Cap": "MC", "Small Cap": "SC"}
CATEGORIES = list(SHORT)
BENCH_NAME = {"Large Cap": "Nifty 100 TRI", "Mid Cap": "Nifty Midcap 100 TRI",
              "Small Cap": "Nifty Smallcap 100 TRI"}
RANK_LEVELS = [1.0, 2.0, 3.0]     # BUY levels: scheme's own mean - k SD
FWD_YEARS = (1, 2)                # forward returns
DATE_FMT = r"dd\/mm\/yyyy"        # Excel date format; "\/" keeps the slash whatever the PC's region is
STALE_DAYS = 10                   # skip a scheme whose last IR is older than this
WHOLE, KNOWN = "Whole history", "Only data up to that date"


# ---------------------------------------------------------------- data

def read_csv(path: Path, columns: list) -> pd.DataFrame:
    """One saved file, indexed by date. A file opened and saved in Excel has 31-12-2025 style
    dates instead of 2025-12-31; both are read."""
    d = pd.read_csv(path, usecols=["Date", *columns], dtype={"Date": str})
    dates = pd.to_datetime(d["Date"], format="%Y-%m-%d", errors="coerce")
    for fmt in ("%d-%m-%Y", "%d/%m/%Y"):
        dates = dates.fillna(pd.to_datetime(d["Date"], format=fmt, errors="coerce"))
    if dates.isna().any():
        raise ValueError(f"{path.name}: date {d['Date'][dates.isna()].iloc[0]!r} could not be read. "
                         "Run python p2.py to rebuild the file.")
    d["Date"] = dates
    return d.set_index("Date").sort_index()


def load_category(category: str) -> tuple:
    """({scheme: IR}, {scheme: NAV}, index closes) from the saved files."""
    irs, navs, closes = {}, {}, []
    for path in sorted((IR_DIR / category).glob("*.csv")):
        d = read_csv(path, ["NAV", "Index", "IR"])
        name = re.sub(r"\s*\(\d+\)$", "", path.stem)
        irs[name] = d["IR"].dropna()
        closes.append(d["Index"])
        nav_file = NAV_DIR / category / path.name
        nav = read_csv(nav_file, ["NAV"])["NAV"] if nav_file.exists() else d["NAV"]
        navs[name] = nav[nav > 0]
    if not irs:
        return irs, navs, pd.Series(dtype=float)
    bench = pd.concat(closes)
    return irs, navs, bench[~bench.index.duplicated()].dropna().sort_index()


# ---------------------------------------------------------------- rank / signal logic

def zone(z: float) -> str:
    if pd.isna(z):
        return "—"
    for k in sorted(RANK_LEVELS, reverse=True):
        if z <= -k:
            return f"below −{k:g}σ"
        if z >= k:
            return f"above +{k:g}σ"
    return "−1σ to +1σ"


def forward_returns(series: pd.Series, days: pd.DatetimeIndex, years: int) -> tuple:
    """(end dates, returns) from the last value on / before each day to the last on / before day + years."""
    s = series.dropna().sort_index()
    if s.empty:
        return [None] * len(days), np.full(len(days), np.nan)
    idx, vals = s.index.values, s.to_numpy(dtype=float)
    i0 = np.searchsorted(idx, days.values, side="right") - 1
    targets = days + pd.DateOffset(years=years)
    i1 = np.searchsorted(idx, targets.values, side="right") - 1
    ok = (i0 >= 0) & (targets <= s.index[-1])
    i0, i1 = np.clip(i0, 0, None), np.clip(i1, 0, None)
    ok &= (days.values - idx[i0]) <= np.timedelta64(7, "D")
    ends = [s.index[j].date() if o else t.date() for j, o, t in zip(i1, ok, targets)]
    return ends, np.where(ok, vals[i1] / vals[i0] - 1, np.nan)


def scheme_rows(name: str, v: pd.Series, days: pd.DatetimeIndex, known_then: bool) -> pd.DataFrame:
    """IR, z and BUY signal of one scheme on each day (last IR on / before the day)."""
    mean = v.expanding(min_periods=2).mean() if known_then else pd.Series(v.mean(), index=v.index)
    sd = v.expanding(min_periods=2).std() if known_then else pd.Series(v.std(), index=v.index)
    x, m, s = v.to_numpy(float), mean.to_numpy(float), sd.to_numpy(float)
    buy = np.full(len(x), np.nan)
    armed = dict.fromkeys(RANK_LEVELS, True)
    for i in range(len(x)):
        if np.isnan(m[i]) or np.isnan(s[i]) or not s[i]:
            continue
        if x[i] >= m[i]:
            armed = dict.fromkeys(RANK_LEVELS, True)
            continue
        for k in RANK_LEVELS:
            if armed[k] and x[i] < m[i] - k * s[i]:
                armed[k] = False
                buy[i] = k                                   # deepest level crossed that day
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(s > 0, (x - m) / s, np.nan)
    t = pd.DataFrame({"IR": x, "Scheme mean": m, "Scheme σ": s, "z": z, "buy": buy, "IR date": v.index},
                     index=v.index)
    pos = np.searchsorted(v.index.values, days.values, side="right") - 1
    last = np.clip(pos, 0, None)
    fresh = (pos >= 0) & ((days.values - v.index.values[last]) <= np.timedelta64(STALE_DAYS, "D"))
    out = t.iloc[last].copy()
    out.index = days
    out = out[fresh]
    out = out[out["z"].notna()]                              # no SD yet: can't be ranked
    on_day = out["IR date"].values == out.index.values       # signal only on the day it fired
    out["BUY signal"] = [f"BUY {k:g}σ" if o and pd.notna(k) else "" for o, k in zip(on_day, out["buy"])]
    out["Scheme"] = name
    return out.drop(columns="buy")


def build_tables(categories, d0, d1, known_then: bool, progress=None) -> tuple:
    """(summary, BUY signals, daily table of every scheme)."""
    days = pd.bdate_range(d0, d1)
    parts = []
    for n, cat in enumerate(categories):
        if progress:
            progress(0.4 * n / len(categories), f"Ranking {cat} schemes...")
        irs, navs, bench = load_category(cat)
        bench_ret = {y: forward_returns(bench, days, y)[1] for y in FWD_YEARS}
        rows = []
        for name, v in irs.items():
            if len(v) < 2:
                continue
            r = scheme_rows(name, v, days, known_then)
            if r.empty:
                continue
            nav = navs[name]
            r["NAV on date"] = nav.reindex(r.index, method="ffill").to_numpy()
            pos = days.get_indexer(r.index)
            for y in FWD_YEARS:
                r[f"{y}Y end date"], r[f"Scheme {y}Y"] = forward_returns(nav, r.index, y)
                r[f"Benchmark {y}Y"] = bench_ret[y][pos]
                r[f"Scheme − Bench {y}Y"] = r[f"Scheme {y}Y"] - r[f"Benchmark {y}Y"]
            rows.append(r)
        if not rows:
            continue
        c = pd.concat(rows).rename_axis("Date").reset_index()
        c["Category"], c["Benchmark"] = cat, BENCH_NAME[cat]
        c["Rank"] = c.groupby("Date")["z"].rank(method="min").astype(int)
        c["Schemes ranked"] = c.groupby("Date")["Scheme"].transform("count")
        parts.append(c)
    if not parts:
        raise ValueError("there is no IR data between these dates")

    df = pd.concat(parts, ignore_index=True)
    df["Zone"] = [zone(z) for z in df["z"]]
    df["Date"], df["IR date"] = df["Date"].dt.date, df["IR date"].dt.date
    cols = ["Date", "Category", "Scheme", "Rank", "Schemes ranked", "Zone", "z", "IR", "IR date",
            "Scheme mean", "Scheme σ", "BUY signal", "Benchmark", "NAV on date"]
    for y in FWD_YEARS:
        cols += [f"{y}Y end date", f"Scheme {y}Y", f"Benchmark {y}Y", f"Scheme − Bench {y}Y"]
    df = df[cols].rename(columns={"z": "z (σ from own mean)"}).sort_values(["Date", "Category", "Rank"])
    buys = df[df["BUY signal"] != ""]

    summary = []
    for cat in categories:
        groups = [(f"BUY {k:g}σ", buys[buys["BUY signal"] == f"BUY {k:g}σ"]) for k in RANK_LEVELS]
        groups += [("Rank 1 every day", df[df["Rank"] == 1]), ("All schemes, all days", df)]
        for label, t in groups:
            t = t[t["Category"] == cat]
            row = {"Category": cat, "Group": label, "Rows": len(t)}
            for y in FWD_YEARS:
                excess = t[f"Scheme − Bench {y}Y"]
                row[f"Avg scheme {y}Y"] = t[f"Scheme {y}Y"].mean()
                row[f"Avg benchmark {y}Y"] = t[f"Benchmark {y}Y"].mean()
                row[f"Avg scheme − bench {y}Y"] = excess.mean()
                row[f"% beat bench {y}Y"] = (excess.dropna() > 0).mean()
            summary.append(row)
    return pd.DataFrame(summary), buys, df


def to_excel(summary, buys, df, categories, progress=None) -> bytes:
    sheets = [("Summary", summary), ("BUY signals", buys)]
    sheets += [(f"{SHORT[c]} daily", df[df["Category"] == c]) for c in categories]
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="xlsxwriter", date_format=DATE_FMT, datetime_format=DATE_FMT) as xw:
        percent = xw.book.add_format({"num_format": "0.00%"})
        for n, (name, t) in enumerate(sheets):
            if progress:
                progress(0.4 + 0.6 * n / len(sheets), f"Writing sheet: {name}...")
            t.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            ws.freeze_panes(1, 3)
            for i, h in enumerate(t.columns):
                is_pct = any(w in h for w in ("1Y", "2Y", "% beat")) and not h.endswith("date")
                ws.set_column(i, i, max(11, min(34 if h == "Scheme" else 24, len(h) + 2)),
                              percent if is_pct else None)
        if progress:
            progress(0.97, "Saving the file...")
    return bio.getvalue()


# ---------------------------------------------------------------- page

def render(oldest_first: bool = True) -> None:
    st.subheader("MF Daily Rank: download Excel")
    if not SUMMARY.exists():
        st.error("No saved IR found (data_ir/ir_summary.csv). Run  python p2.py  first.")
        return
    info = pd.read_csv(SUMMARY, parse_dates=["Latest date"])
    ranked = info[info["IR days"] >= 2]
    first, last = pd.Timestamp("2007-04-01").date(), ranked["Latest date"].max().date()

    c1, c2, c3, c4 = st.columns([1.1, 1.1, 2.4, 1.8], vertical_alignment="bottom")
    d0 = c1.date_input("Start date", min(pd.Timestamp("2018-01-01").date(), last), min_value=first,
                       max_value=last, format="DD/MM/YYYY", key="mfr_from")
    d1 = c2.date_input("End date", last, min_value=first, max_value=last, format="DD/MM/YYYY", key="mfr_to",
                       help=f"IR is saved up to {last:%d/%m/%Y}. Run p2.py to update it.")
    cats = c3.multiselect("Categories", CATEGORIES, default=CATEGORIES, key="mfr_cats")
    basis = c4.selectbox("Mean and σ from", [WHOLE, KNOWN], key="mfr_basis",
                         help="Whole history also uses IR from after each day. "
                              "The second option uses only what was known on that day.")
    cats = [c for c in CATEGORIES if c in cats]
    settings = (d0, d1, tuple(cats), basis, SUMMARY.stat().st_mtime)

    if st.button("Build Excel", type="primary", key="mfr_go"):
        if not cats or d0 > d1:
            st.warning("Pick at least one category, and a start date on or before the end date.")
        else:
            bar = st.progress(0.0, "Building...")
            try:
                tables = build_tables(cats, d0, d1, basis == KNOWN, bar.progress)
                st.session_state["mfr_file"] = (settings, to_excel(*tables, cats, bar.progress))
            except Exception as e:                           # noqa: BLE001
                st.session_state.pop("mfr_file", None)
                st.error(f"Could not build the Excel: {e}")
            bar.empty()

    built = st.session_state.get("mfr_file")
    if built and built[0] == settings:
        st.download_button("⬇️ Download Excel", built[1], key="mfr_dl",
                           file_name=f"mf_daily_rank_signals_{d0:%Y%m%d}_{d1:%Y%m%d}.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    elif built:
        st.info("The settings changed. Press Build Excel again.")

    young = info[info["IR days"] < 2]["Scheme"].str.replace(r"\s*\(\d+\)$", "", regex=True)
    text = f"{len(info)} schemes in this project, {len(ranked)} with an IR to rank."
    if len(young):
        text += f" Not ranked yet (under 1 year old): {', '.join(young)}."
    st.caption(text)
    st.caption("Sheets: Summary (average forward returns after each BUY level, after rank 1 and for all days), "
               "BUY signals (only the days a signal fired), and one daily sheet per category.")