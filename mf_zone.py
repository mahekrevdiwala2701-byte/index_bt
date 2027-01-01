"""Tab: MF Zone Pivots, and the scheme-picking logic used by mf_portfolio.py.

The IR and the scheme sigma come from the same code as the MF Daily Rank page (mf_rank.py).

Pivot 1 = one row per year, month and scheme: average IR, scheme sigma, scheme - benchmark over the
          next 1 year (and 2 years).
Pivot 2 = Pivot 1 grouped into zones: scheme sigma (rows) x IR (columns). Each zone gets a score:
            score = share of months that beat the benchmark x average gain / average loss
          If a zone never lost, gain / loss counts as 5. An empty zone scores 0.
          This is the formula in the Pivot Table 2 tab of the Google Sheets.

Picking a scheme on a day (the score of a zone is also called its edge):
  1. find the zone of every scheme in the month of that day and in the 2 months before it
     (bought in May: May, April and March) and take the highest edge of the 3 months
  2. same edge       -> higher Grand Total of the sigma row, then of the IR column
  3. still the same  -> biggest AUM
  A. Schemes with an edge above 1 in those 3 months come first.
  B. Then schemes with an edge above 0.8 when a 4th month is added (bought in May: February).
  C. All others are never picked.
  Inside A and B the order is the one of steps 1 to 3.
With "Selected dates", the zones are built only from the days between the Start and End date.
"""
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import mf_rank
import mf_store
from mf_store import EXCESS1, EXCESS2

ROOT = Path(__file__).resolve().parent
AUM_FILE = ROOT / "data" / "Latest_AUM.csv"
CATEGORIES = mf_rank.CATEGORIES
FIRST_DAY = pd.Timestamp("2018-01-01")          # default From date, same as the Google Sheets

IR_EDGES = [-np.inf, -100, -75, -50, -25, 0, 25, 50, 75, 100, np.inf]
IR_LABELS = ["< -100", "-100 - -75", "-75 - -50", "-50 - -25", "-25 - 0",
             "0 - 25", "25 - 50", "50 - 75", "75 - 100", "> 100"]
SIGMA_EDGES = [-np.inf, 35, 40, 45, 50, 55, 60, 65, np.inf]
SIGMA_LABELS = ["< 35", "35 - 40", "40 - 45", "45 - 50", "50 - 55", "55 - 60", "60 - 65", "> 65"]
NO_LOSS = 5.0                                   # gain / loss when a zone has no losing month
TOTAL = "Grand Total"
LOOKBACK = 3                                    # months checked for a pick: the month of the day + 2 before it
LOOKBACK_MORE = 4                               # months checked for a scheme without a good edge in LOOKBACK months
MIN_EDGE = 1.0                                  # a scheme with a zone score above this is picked before the others
MIN_EDGE_MORE = 0.8                             # the same limit when LOOKBACK_MORE months are checked
PICK_LABELS = ["Yes", f"Yes, with {LOOKBACK_MORE} months", "No"]                      # groups A, B and C
EDGE_COLUMNS = ["Edge this month", *[f"Edge {k} month{'s' if k > 1 else ''} back" for k in range(1, LOOKBACK_MORE)]]
RANK_COLUMNS = ["Pick order", "Scheme", "Can be picked", "Zone score", "Best month", "Sigma zone", "IR zone",
                "σ row total", "IR column total", "AUM (₹ crore)", *EDGE_COLUMNS, "IR", "Sigma"]

WHOLE = "Selected dates (Start date to End date)"
KNOWN = "Only what was known on that day"


# ---------------------------------------------------------------- data

def data_stamp() -> tuple:
    """Changes when p2.py writes new files or when any code file here is changed, so cached results are rebuilt."""
    code = sorted(Path(__file__).resolve().parent.glob("*.py"))
    return tuple(p.stat().st_mtime for p in (mf_rank.SUMMARY, AUM_FILE, *code) if p.exists())


def plain_name(name: str) -> str:
    """Same text for 'UTI - Large Cap Fund' and 'UTI Large Cap Fund'."""
    return re.sub(r"erstwhile.*|bluechip|fund|[^a-z0-9]", "", str(name).lower())


def load_aum() -> pd.DataFrame:
    return _aum(data_stamp())


@st.cache_data(show_spinner=False, max_entries=2)
def _aum(stamp: tuple) -> pd.DataFrame:
    """Columns AUM and AUM date, indexed by (category, scheme name used by mf_rank).
    Matched by scheme code; a row without a code is matched by category and name."""
    aum = pd.read_csv(AUM_FILE, dtype={"Scheme Code": str})
    aum["Scheme Code"] = aum["Scheme Code"].str.strip().str.replace(r"\.0$", "", regex=True)
    by_code = aum.dropna(subset=["Scheme Code"]).drop_duplicates("Scheme Code", keep="last").set_index("Scheme Code")
    aum["key"] = aum["Category"] + "|" + aum["Scheme Name"].map(plain_name)
    by_name = aum.drop_duplicates("key", keep="last").set_index("key")

    info = pd.read_csv(mf_rank.SUMMARY, dtype={"Code": str})
    info["Scheme"] = info["Scheme"].str.replace(r"\s*\(\d+\)$", "", regex=True)
    out = info[["Category", "Scheme", "Code"]].copy()
    key = out["Category"] + "|" + out["Scheme"].map(plain_name)
    for col, src in (("AUM", "AUM (Rs Crore)"), ("AUM date", "AUM Date")):
        out[col] = out["Code"].map(by_code[src]).fillna(key.map(by_name[src]))
    out = out.sort_values("AUM", na_position="first").drop_duplicates(["Category", "Scheme"], keep="last")
    return out.set_index(["Category", "Scheme"]).sort_index()


class Daily:
    """The saved daily table of one category, indexed so that any dates can be picked out fast.
    Shared by every page and session: never change it in place."""

    def __init__(self, table: pd.DataFrame):
        self.table = table
        dates = table["Date"].to_numpy()
        self.by_date = np.argsort(dates, kind="stable")
        self.sorted_dates = dates[self.by_date]
        # days with a 1-year result, and one number per year + month + scheme to group them by
        self.scored = table[table[EXCESS1].notna()].reset_index(drop=True)
        self.schemes = np.array(sorted(table["Scheme"].unique()), dtype=object)
        code = pd.Index(self.schemes).get_indexer(self.scored["Scheme"])
        day = self.scored["Date"].dt
        self.group = ((day.year * 12 + day.month - 1).to_numpy(np.int64) * len(self.schemes) + code)

    def latest(self, day: pd.Timestamp) -> pd.DataFrame:
        """Last row of every scheme on / before the day, if it is not older than STALE_DAYS."""
        after = (day - pd.Timedelta(days=mf_rank.STALE_DAYS)).to_datetime64()
        lo, hi = (np.searchsorted(self.sorted_dates, x, side="right") for x in (after, day.to_datetime64()))
        return self.table.iloc[np.sort(self.by_date[lo:hi])].drop_duplicates("Scheme", keep="last")


@st.cache_resource(show_spinner="Opening the saved MF history (slow only after new data arrives)...", max_entries=1)
def history(stamp: tuple) -> dict:
    """{category: {"whole": Daily, "known": Daily, "nav": {scheme: NAV}}}"""
    return {c: {"whole": Daily(t["whole"]), "known": Daily(t["known"]),
                "nav": {n: t["nav"][n].dropna() for n in t["nav"]}}
            for c, t in mf_store.load().items()}


def daily(category: str, known_then: bool, stamp: tuple) -> Daily:
    return history(stamp)[category][mf_store.BASES[known_then]]


def nav_series(category: str, stamp: tuple) -> dict:
    return history(stamp)[category]["nav"]


# ---------------------------------------------------------------- pivots

def add_zone(t: pd.DataFrame) -> pd.DataFrame:
    """Lower edge is included, as in Google Sheets: IR 25 is in 25 - 50."""
    t = t.copy()
    t["IR zone"] = pd.cut(t["IR"], IR_EDGES, right=False, labels=IR_LABELS).astype(str)
    t["Sigma zone"] = pd.cut(t["Sigma"], SIGMA_EDGES, right=False, labels=SIGMA_LABELS).astype(str)
    return t


@st.cache_data(show_spinner=False, max_entries=200)
def pivot1(category: str, known_then: bool, stamp: tuple, span: tuple = ()) -> pd.DataFrame:
    """One row per year, month and scheme, from the days inside span = (from date, to date). Days without a 1-year result yet are left out, as in the sheets."""
    h = daily(category, known_then, stamp)
    d, group = h.scored, h.group
    if span:
        keep = d["Date"].between(pd.Timestamp(span[0]), pd.Timestamp(span[1])).to_numpy()
        d, group = d[keep], group[keep]
    g = d.groupby(group)
    p = g[["IR", "Sigma", EXCESS1, EXCESS2]].mean()
    p["Last day"] = g["Date"].max()
    month, scheme = np.divmod(p.index.to_numpy(np.int64), len(h.schemes))
    p.insert(0, "Year", month // 12)
    p.insert(1, "Month", month % 12 + 1)
    p.insert(2, "Scheme", h.schemes[scheme])
    return add_zone(p.reset_index(drop=True))


def score(excess: pd.Series) -> float:
    """share of wins x average win / average loss."""
    e = excess.dropna()
    wins, losses = e[e > 0], e[e < 0]
    if wins.empty:
        return 0.0
    ratio = wins.mean() / -losses.mean() if len(losses) else NO_LOSS
    return len(wins) / len(e) * ratio


def pivot2(p1: pd.DataFrame, value=score) -> pd.DataFrame:
    """Sigma zones x IR zones, with a Grand Total row and column."""
    p = p1.dropna(subset=[EXCESS1])
    out = pd.DataFrame(0.0, index=[*SIGMA_LABELS, TOTAL], columns=[*IR_LABELS, TOTAL])
    for (s, i), g in p.groupby(["Sigma zone", "IR zone"]):
        out.loc[s, i] = value(g[EXCESS1])
    for s, g in p.groupby("Sigma zone"):
        out.loc[s, TOTAL] = value(g[EXCESS1])
    for i, g in p.groupby("IR zone"):
        out.loc[TOTAL, i] = value(g[EXCESS1])
    if len(p):
        out.loc[TOTAL, TOTAL] = value(p[EXCESS1])
    out.index.name = "Scheme σ \\ IR"
    return out


def score_table(p1: pd.DataFrame) -> pd.DataFrame:
    """Same numbers as pivot2(p1), all zones at once instead of one by one."""
    e = p1[EXCESS1].to_numpy(float)
    row = pd.Index(SIGMA_LABELS).get_indexer(p1["Sigma zone"])
    col = pd.Index(IR_LABELS).get_indexer(p1["IR zone"])
    shape = len(SIGMA_LABELS) + 1, len(IR_LABELS) + 1

    def add_up(keep, values=None):
        t = np.zeros(shape)
        np.add.at(t, (row[keep], col[keep]), 1.0 if values is None else values[keep])
        t[-1], t[:, -1] = t.sum(axis=0), t.sum(axis=1)
        t[-1, -1] = t[-1, :-1].sum()
        return t

    known, up, down = ~np.isnan(e), e > 0, e < 0
    months, wins, losses = add_up(known), add_up(up), add_up(down)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(losses > 0, (add_up(up, e) / wins) / (-add_up(down, e) / losses), NO_LOSS)
        z = np.where(wins > 0, wins / months * ratio, 0.0)
    out = pd.DataFrame(z, index=[*SIGMA_LABELS, TOTAL], columns=[*IR_LABELS, TOTAL])
    out.index.name = "Scheme σ \\ IR"
    return out


@st.cache_data(show_spinner=False, max_entries=5000)
def zone_scores(category: str, day, basis: str, span: tuple, stamp: tuple) -> pd.DataFrame:
    """Pivot 2 to use on a day. KNOWN keeps only months whose 1-year result was already in."""
    known = basis == KNOWN
    p = pivot1(category, known, stamp, () if known else span)
    if known:
        p = p[p["Last day"] + pd.DateOffset(years=1) <= day]
    return score_table(p)


# ---------------------------------------------------------------- pick

def rank_schemes(category: str, day: pd.Timestamp, basis: str = WHOLE, span: tuple = ()) -> pd.DataFrame:
    """Every scheme on a day, best pick first. "Can be picked" = its group in PICK_LABELS."""
    return _rank(category, day, basis, span, data_stamp())


@st.cache_resource(show_spinner=False, max_entries=5000)
def _schemes_on(category: str, day: pd.Timestamp, known: bool, stamp: tuple) -> pd.DataFrame:
    """Zone of every scheme in the month of the day and in the months before it (LOOKBACK_MORE in all): one
    row per scheme and month. IR and sigma are monthly averages, as in Pivot 1; the month of the day
    is averaged only up to that day. A scheme with no IR now is left out, because it cannot be bought.
    Does not depend on the dates picked on the page. Shared: never change it in place."""
    h = daily(category, known, stamp)
    first = day.to_period("M") - (LOOKBACK_MORE - 1)
    lo = np.searchsorted(h.sorted_dates, first.start_time.to_datetime64(), side="left")
    hi = np.searchsorted(h.sorted_dates, day.to_datetime64(), side="right")
    t = h.table.iloc[h.by_date[lo:hi]]
    t = t[t["Scheme"].isin(h.latest(day)["Scheme"])]
    d = (t.groupby(["Scheme", t["Date"].dt.to_period("M").rename("Month")])[["IR", "Sigma"]].mean().reset_index())
    d["Months back"] = [(day.to_period("M") - m).n for m in d["Month"]]
    d["AUM (₹ crore)"] = d["Scheme"].map(load_aum().loc[category]["AUM"])
    return add_zone(d)


@st.cache_data(show_spinner=False, max_entries=5000)
def _rank(category: str, day: pd.Timestamp, basis: str, span: tuple, stamp: tuple) -> pd.DataFrame:
    known = basis == KNOWN
    d = _schemes_on(category, day, known, stamp)
    if d.empty:
        return pd.DataFrame(columns=RANK_COLUMNS)
    z = zone_scores(category, day if known else None, basis, span, stamp)
    grid = z.to_numpy()
    row, col = z.index.get_indexer(d["Sigma zone"]), z.columns.get_indexer(d["IR zone"])
    # rounding stops tiny float differences from breaking a real tie
    d = d.assign(**{"Zone score": grid[row, col].round(9), "σ row total": grid[row, -1].round(9),
                    "IR column total": grid[-1, col].round(9)})
    # group 0 = above MIN_EDGE in LOOKBACK months, 1 = above MIN_EDGE_MORE in LOOKBACK_MORE months, 2 = neither
    good = d["Zone score"] > MIN_EDGE
    early = d["Months back"] < LOOKBACK
    group = np.where((good & early).groupby(d["Scheme"]).transform("any"), 0,
                     np.where((d["Zone score"] > MIN_EDGE_MORE).groupby(d["Scheme"]).transform("any"), 1, 2))
    d["Group"] = group
    # best first; every scheme then keeps only its best month (group 0 never uses the extra month)
    out = d[early | (d["Group"] > 0)].sort_values(["Group", "Zone score", "σ row total", "IR column total", "AUM (₹ crore)", "Months back"],
                        ascending=[True, False, False, False, False, True], na_position="last", kind="stable")
    out = out.drop_duplicates("Scheme").reset_index(drop=True)
    by_month = d.pivot(index="Scheme", columns="Months back", values="Zone score")
    for k, name in enumerate(EDGE_COLUMNS):
        out[name] = out["Scheme"].map(by_month[k]) if k in by_month else np.nan
    out["Best month"] = out["Month"].dt.strftime("%b %Y")
    out["Can be picked"] = out["Group"].map(dict(enumerate(PICK_LABELS)))
    out["Pick order"] = range(1, len(out) + 1)
    return out[RANK_COLUMNS]


# ---------------------------------------------------------------- page

def score_colour(v) -> str:
    if v >= 1:
        return f"background-color: rgba(22,163,74,{min(0.2 + v / 8, 0.75):.2f}); color: #0f172a"
    return f"background-color: rgba(220,38,38,{0.55 * (1 - v):.2f}); color: #0f172a" if v < 0.3 else ""


def styled_scores(z: pd.DataFrame):
    return (z.style.format("{:.2f}")
            .map(score_colour, subset=pd.IndexSlice[SIGMA_LABELS, IR_LABELS]))


def blocks(p1: pd.DataFrame) -> dict:
    """The tables behind the score, in the same order as the Pivot Table 2 tab."""
    return {"Months that beat the benchmark": pivot2(p1, lambda e: float((e > 0).sum())),
            "All months": pivot2(p1, lambda e: float(len(e))),
            "Average gain (Scheme − Bench 1Y)": pivot2(p1, lambda e: e[e > 0].mean()),
            "Average loss (Scheme − Bench 1Y)": pivot2(p1, lambda e: e[e < 0].mean())}


def write_table(book, name: str, t: pd.DataFrame, day_fmt, head):
    """Same sheet as DataFrame.to_excel(index=False), but written column by column, which is much faster."""
    ws = book.add_worksheet(name)
    ws.write_row(0, 0, list(t.columns), head)
    for j, c in enumerate(t.columns):
        values = t[c]
        if pd.api.types.is_numeric_dtype(values):
            write, extra = ws.write_number, ()
        elif c == "Date" or c.endswith("date"):         # Excel stores a date as days since 30/12/1899
            values = (pd.to_datetime(values) - pd.Timestamp("1899-12-30")) / pd.Timedelta(days=1)
            write, extra = ws.write_number, (day_fmt,)
        else:
            write, extra = ws.write_string, ()
        for i, (v, blank) in enumerate(zip(values.tolist(), values.isna().tolist()), 1):
            if not blank:
                write(i, j, v, *extra)
    return ws


def zones_excel(d0, d1, categories=tuple(CATEGORIES), progress=None) -> bytes:
    """Every daily observation between two dates, Pivot 1 and Pivot 2, for each category."""
    stamp, span, bio = data_stamp(), (d0, d1), io.BytesIO()
    tell = progress or (lambda *_: None)
    with pd.ExcelWriter(bio, engine="xlsxwriter", date_format=mf_rank.DATE_FMT,
                        datetime_format=mf_rank.DATE_FMT) as xw:
        fmt = lambda **k: xw.book.add_format(k)                                      # noqa: E731
        pct, num, whole = (fmt(num_format=f) for f in ("0.00%", "0.00", "0"))
        day_fmt, plain_head = fmt(num_format=mf_rank.DATE_FMT), fmt(bold=True, border=1, align="center", valign="top")
        head, title = fmt(bold=True, bg_color="#DCE6F1", border=1), fmt(bold=True, font_size=12)
        sheets = {}
        for n, cat in enumerate(categories):
            tell(n / len(categories), f"{cat}: daily observations...")
            short = mf_rank.SHORT[cat]
            p = pivot1(cat, False, stamp, span)
            z = pivot2(p)

            # Pivot 2: the 4 tables, then the score as a formula on them
            ws = xw.book.add_worksheet(f"{short} Pivot 2")
            ws.set_column(0, 0, 34)
            ws.set_column(1, len(z.columns), 12)
            ws.write(0, 0, f"{cat}: {pd.Timestamp(d0):%d/%m/%Y} to {pd.Timestamp(d1):%d/%m/%Y}", title)
            top, row = {}, 2
            tables = [*blocks(p).items(), ("Zone score", z)]
            for name, t in tables:
                ws.write(row, 0, name, title)
                ws.write_row(row + 1, 0, ["Scheme σ / IR", *t.columns], head)
                top[name] = row + 2
                style = pct if "Average" in name else num if name == "Zone score" else whole
                for i, s in enumerate(t.index):
                    ws.write(row + 2 + i, 0, s, head)
                    for j, v in enumerate(t.loc[s]):
                        if name == "Zone score":
                            c = [f"{chr(66 + j)}{top[k] + i + 1}" for k, _ in tables[:4]]
                            ws.write_formula(row + 2 + i, 1 + j, f'=IFERROR({c[0]}/{c[1]}*IF({c[3]}="",{NO_LOSS:g},'
                                             f'{c[2]}/-{c[3]}),0)', style, v)
                        elif pd.notna(v) and v != 0:
                            ws.write_number(row + 2 + i, 1 + j, v, style)
                row += len(t) + 4
            r0 = top["Zone score"]
            ws.conditional_format(r0, 1, r0 + len(SIGMA_LABELS) - 1, len(IR_LABELS), {
                "type": "3_color_scale", "min_color": "#E67C73", "mid_color": "#FFFFFF", "max_color": "#57BB8A",
                "mid_type": "num", "mid_value": 0.5})

            cols = ["Year", "Month", "Scheme", "IR", "Sigma", EXCESS1, EXCESS2, "Sigma zone", "IR zone"]
            sheets[f"{short} Pivot 1"] = p[cols]
            d = mf_rank.build_tables([cat], d0, d1, False)[2]
            d = add_zone(d.rename(columns={"Scheme σ": "Sigma"})).rename(columns={"Sigma": "Scheme σ"})
            d["Zone score"] = [z.loc[s, i] for s, i in zip(d["Sigma zone"], d["IR zone"])]
            d["AUM (₹ crore)"] = d["Scheme"].map(load_aum().loc[cat]["AUM"])
            sheets[f"{short} daily"] = d
        for n, (name, t) in enumerate(sheets.items()):
            tell(0.4 + 0.55 * n / len(sheets), f"Writing sheet: {name}...")
            ws = write_table(xw.book, name, t, day_fmt, plain_head)
            ws.freeze_panes(1, 3)
            ws.autofilter(0, 0, len(t), len(t.columns) - 1)
            for i, h in enumerate(t.columns):
                is_pct = ("1Y" in h or "2Y" in h) and not h.endswith("date")
                ws.set_column(i, i, 40 if h == "Scheme" else max(11, min(24, len(h) + 2)), pct if is_pct else None)
        tell(0.97, "Saving the file...")
    return bio.getvalue()


def excel_button(d0, d1, key: str, categories=tuple(CATEGORIES)) -> None:
    """Build and download the observations and zones for the selected dates."""
    want = (d0, d1, tuple(categories), data_stamp())
    if st.button("Build Excel: all observations and zones for these dates", key=f"{key}_build", type="primary"):
        bar = st.progress(0.0, "Building...")
        try:
            st.session_state[f"{key}_file"] = (want, zones_excel(d0, d1, categories, bar.progress))
        except Exception as e:                                                       # noqa: BLE001
            st.error(f"Could not build the Excel: {e}")
        bar.empty()
    built = st.session_state.get(f"{key}_file")
    if built and built[0] == want:
        st.download_button("⬇️ Download Excel", built[1], f"mf_zones_{d0:%Y%m%d}_{d1:%Y%m%d}.xlsx", key=f"{key}_dl")
    elif built:
        st.info("The dates changed. Press Build Excel again.")


def last_ir_day():
    return pd.read_csv(mf_rank.SUMMARY, parse_dates=["Latest date"])["Latest date"].max().date()


@st.fragment                                    # a click here does not rerun the other tabs
def render(oldest_first: bool = True) -> None:
    st.subheader("MF Zone Pivots")
    if not mf_rank.SUMMARY.exists():
        st.error("No saved IR found. Run  python p2.py  first.")
        return
    first, last = pd.Timestamp("2007-04-01").date(), last_ir_day()
    c1, c2, c3 = st.columns(3)
    d0 = c1.date_input("From date", FIRST_DAY.date(), min_value=first, max_value=last, format="DD/MM/YYYY",
                       key="mfz_from")
    d1 = c2.date_input("To date", last, min_value=first, max_value=last, format="DD/MM/YYYY", key="mfz_to")
    cat = c3.selectbox("Category to show", CATEGORIES, key="mfz_cat")
    if d0 > d1:
        st.warning("From date must be on or before To date.")
        return
    excel_button(d0, d1, "mfz")
    p = pivot1(cat, False, data_stamp(), (d0, d1))
    if p.empty:
        st.warning("No zone can be scored: no day between these dates has a 1-year result yet. "
                   "Pick an earlier From date. The Excel still has the daily observations.")
        return

    st.markdown("**Pivot 2: score of every zone**")
    st.dataframe(styled_scores(pivot2(p)), use_container_width=True)
    st.caption("Score = share of months that beat the benchmark over the next year × average gain ÷ "
               f"average loss. A zone that never lost uses {NO_LOSS:g} for gain ÷ loss. Empty zones are 0. "
               "Only days that already have a 1-year result can be scored, so the latest year is left out. "
               "σ is the scheme's σ over its whole IR history, as on the MF Daily Rank page.")
    with st.expander("Tables behind the score"):
        for name, t in blocks(p).items():
            st.markdown(f"**{name}**")
            st.dataframe(t.style.format("{:.2%}" if "Average" in name else "{:.0f}", na_rep=""),
                         use_container_width=True)

    st.markdown("**Pivot 1: monthly average of every scheme**")
    show = p[["Year", "Month", "Scheme", "IR", "Sigma", EXCESS1, EXCESS2, "Sigma zone", "IR zone"]]
    show = show.sort_values(["Year", "Month", "Scheme"], ascending=[oldest_first, oldest_first, True])
    for c in (EXCESS1, EXCESS2):
        show[c] = show[c] * 100
    num = st.column_config.NumberColumn
    st.dataframe(show, hide_index=True, use_container_width=True, height=420, column_config={
        "Year": num(format="%d"), "IR": num(format="%.2f"), "Sigma": num("Scheme σ", format="%.2f"),
        EXCESS1: num(format="%.2f%%"), EXCESS2: num(format="%.2f%%")})