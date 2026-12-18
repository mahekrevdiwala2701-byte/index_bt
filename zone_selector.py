"""Zone-based yearly MF scheme selection - dashboard.

Run with:  streamlit run zone_app.py

Put your exports (e.g. LARGECAP_/MIDCAP_/SMALLCAP_mf_daily_rank_signals_*.xlsx)
in the `data/` folder, or upload them in the sidebar.
"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.zone_strategy import (DEFAULT_ZONES, IR_LABELS, SIGMA_EDGES, _labels, add_buckets,
                               build_csv, load_daily, run_backtest, summary_metrics, zone_stats)

st.set_page_config(page_title="Zone Scheme Selector", page_icon="📈", layout="wide")

DATA_DIR = Path(__file__).parent / "data"


@st.cache_data(show_spinner="Reading file…")
def _load_path(path: str) -> pd.DataFrame:
    return load_daily(path)


@st.cache_data(show_spinner="Reading file…")
def _load_upload(name: str, raw: bytes) -> pd.DataFrame:
    import io
    buf = io.BytesIO(raw)
    buf.name = name
    return load_daily(buf)


def pct(x):
    return "—" if pd.isna(x) else f"{x * 100:.2f}%"


# ---------------------------------------------------------------- sidebar
st.sidebar.header("Data")
uploads = st.sidebar.file_uploader("Upload daily rank-signal files (xlsx/csv)",
                                   type=["xlsx", "csv"], accept_multiple_files=True)
frames = [_load_upload(u.name, u.getvalue()) for u in uploads or []]
for p in sorted(DATA_DIR.glob("*mf_daily_rank_signals*")):
    frames.append(_load_path(str(p)))
if not frames:
    st.info("Upload your MIDCAP / SMALLCAP / LARGECAP `*_mf_daily_rank_signals_*.xlsx` "
            "files in the sidebar (or put them in `data/`).")
    st.stop()
data = pd.concat(frames, ignore_index=True).drop_duplicates(["Date", "Category", "Scheme"])

caps = [c for c in ["Large Cap", "Mid Cap", "Small Cap"] if c in set(data["Category"])]
cap = st.sidebar.selectbox("CAP", caps)

st.sidebar.header("Strategy")
mode_label = st.sidebar.radio(
    "Zone source",
    ["Manual zones (my pivot analysis)", "Walk-forward (learnt from past only)"],
    help="Manual uses the zones you read off your pivot tables - those pivots used all years, "
         "so results are in-sample. Walk-forward rebuilds the zones every year using only "
         "rows whose 1-year result was already known on that date.")
mode = "manual" if mode_label.startswith("Manual") else "walk_forward"
max_schemes = st.sidebar.slider("Max schemes per year", 1, 10, 3)
rebal_month = st.sidebar.selectbox("Rebalance month", list(range(1, 13)), index=0,
                                   format_func=lambda m: pd.Timestamp(2000, m, 1).strftime("%B"))
fallback = st.sidebar.radio(
    "If no scheme is in a zone", ["all", "cash"],
    format_func=lambda f: {"all": "Hold all schemes (category avg)", "cash": "Stay in cash"}[f])
sigma_mode = st.sidebar.radio(
    "Scheme σ", ["file", "expanding"],
    format_func=lambda s: {"file": "As in file (full history)",
                           "expanding": "Expanding (no look-ahead)"}[s],
    help="The σ in your file is one number per scheme computed on all years. "
         "'Expanding' recomputes it each day from past IR only.")

wf = {}
if mode == "walk_forward":
    st.sidebar.caption("Walk-forward zone filters")
    wf = dict(wf_min_rows=st.sidebar.number_input("Min rows in zone", 5, 500, 30),
              wf_min_success=st.sidebar.slider("Min success %", 40, 90, 55),
              wf_min_excess=st.sidebar.slider("Min avg excess 1Y (%)", -5.0, 10.0, 0.0, 0.5) / 100,
              wf_top_k=st.sidebar.slider("Max zones used", 1, 15, 6))

zones = None
if mode == "manual":
    st.sidebar.caption("Edit zones (priority 1 is bought first)")
    sig_labels = _labels(SIGMA_EDGES[cap])
    zdf = pd.DataFrame(DEFAULT_ZONES[cap], columns=["Sigma bucket", "IR bucket", "Priority"])
    zdf = st.sidebar.data_editor(
        zdf, num_rows="dynamic", key=f"zones_{cap}", width="stretch",
        column_config={
            "Sigma bucket": st.column_config.SelectboxColumn(options=sig_labels, required=True),
            "IR bucket": st.column_config.SelectboxColumn(options=IR_LABELS, required=True),
            "Priority": st.column_config.NumberColumn(min_value=1, max_value=5, step=1, required=True),
        })
    zones = [tuple(r) for r in zdf.dropna().itertuples(index=False)]

# ---------------------------------------------------------------- run
cap_df = data[data["Category"] == cap]
details, yearly, curve, zones_by_year = run_backtest(
    cap_df, cap, mode=mode, zones=zones, max_schemes=max_schemes,
    rebal_month=rebal_month, sigma_mode=sigma_mode, fallback=fallback, **wf)

tab1, tab2 = st.tabs(["📈 Yearly zone selection", "Dashboard 2"])

with tab1:
    st.title(f"{cap} — yearly zone-based scheme selection")
    if yearly.empty:
        st.warning("No rebalance dates found.")
        st.stop()

    m = summary_metrics(yearly, curve)
    c = st.columns(7)
    c[0].metric("CAGR", pct(m["CAGR"]))
    c[1].metric("Total return", pct(m["Total return"]))
    c[2].metric("Max drawdown", pct(m["Max drawdown"]))
    c[3].metric("Full-yr CAGR", pct(m["Full-year CAGR (portfolio)"]))
    c[4].metric("Benchmark CAGR", pct(m["Full-year CAGR (benchmark)"]))
    c[5].metric("Avg yearly excess", pct(m["Avg yearly excess"]))
    c[6].metric("Years beat bench", m["Years beating benchmark"])

    # --- growth curve
    st.subheader("Growth of 100")
    bench_pts = [{"Date": pd.Timestamp(yearly["From"].iloc[0]), "Value": 100.0}]
    v = 100.0
    for _, r in yearly.iterrows():
        if pd.isna(r["Benchmark return"]):
            break
        v *= 1 + r["Benchmark return"]
        bench_pts.append({"Date": pd.Timestamp(r["To"]), "Value": v})
    cdf = pd.concat([
        curve.rename("Value").reset_index().rename(columns={"index": "Date"}).assign(Series="Portfolio (daily)"),
        pd.DataFrame(bench_pts).assign(Series="Benchmark (yearly 1Y)"),
    ])
    st.altair_chart(
        alt.Chart(cdf).mark_line(point=alt.OverlayMarkDef(size=20)).encode(
            x="Date:T", y=alt.Y("Value:Q", title="Value"),
            color=alt.Color("Series:N", scale=alt.Scale(range=["#2a6fdb", "#e8833a"])),
            tooltip=["Date:T", "Series:N", alt.Tooltip("Value:Q", format=".1f")]),
        width="stretch")

    # --- yearly bars
    st.subheader("Year by year: portfolio vs benchmark")
    yb = yearly.melt(id_vars="Year", value_vars=["Portfolio return", "Benchmark return",
                                                 "All-schemes avg return"],
                     var_name="Series", value_name="Return").dropna()
    st.altair_chart(
        alt.Chart(yb).mark_bar().encode(
            x=alt.X("Year:O"), xOffset="Series:N",
            y=alt.Y("Return:Q", axis=alt.Axis(format="%")),
            color=alt.Color("Series:N", scale=alt.Scale(range=["#2a6fdb", "#e8833a", "#9aa5b1"])),
            tooltip=["Year", "Series", alt.Tooltip("Return:Q", format=".2%")]),
        width="stretch")

    # --- drawdown
    st.subheader("Drawdown")
    dd = (curve / curve.cummax() - 1).rename("Drawdown").reset_index().rename(columns={"index": "Date"})
    st.altair_chart(alt.Chart(dd).mark_area(color="#d9534f", opacity=0.5).encode(
        x="Date:T", y=alt.Y("Drawdown:Q", axis=alt.Axis(format="%"))), width="stretch")

    # --- yearly table
    st.subheader("Yearly picks")
    show = yearly.copy()
    for col in ["Portfolio return", "Benchmark return", "Excess vs benchmark",
                "All-schemes avg return", "Excess vs all-schemes avg"]:
        show[col] = show[col].map(pct)
    show["Portfolio value"] = show["Portfolio value"].round(1)
    st.dataframe(show, width="stretch", hide_index=True)

    # --- per year detail
    st.subheader("Every scheme on each rebalance date")
    yr = st.selectbox("Year", yearly["Year"].tolist(), index=len(yearly) - 1)
    dyr = details[pd.to_datetime(details["Hold from"]).dt.year == yr]
    cols = ["Scheme", "IR", "Sigma used", "Sigma bucket", "IR bucket", "Priority",
            "Selected", "Entry NAV", "Exit NAV", "Hold return", "Scheme − Bench 1Y"]
    st.dataframe(dyr[[c for c in cols if c in dyr]].sort_values(["Selected", "Priority", "IR"],
                 ascending=[False, True, True]).style.format(
                     {"IR": "{:.1f}", "Sigma used": "{:.1f}", "Hold return": "{:.2%}",
                      "Scheme − Bench 1Y": "{:.2%}"}, na_rep="—"),
                 width="stretch", hide_index=True)
    st.caption("Zones used this year: " + ", ".join(
        f"P{p}: σ {s} / IR {r}" for s, r, p in sorted(zones_by_year.get(yr, []), key=lambda t: t[2]))
        or "none")

    # --- zone heatmap (check against your pivot)
    with st.expander("Zone heatmap (all data) — check against your pivot"):
        zs = zone_stats(add_buckets(cap_df, cap, sigma_mode))
        metric = st.radio("Show", ["Success %", "Avg excess 1Y"], horizontal=True)
        zz = set((s, r) for s, r, _ in (zones or []))
        zs["Chosen"] = [(s, r) in zz for s, r in zip(zs["Sigma bucket"], zs["IR bucket"])]
        base = alt.Chart(zs).encode(
            x=alt.X("IR bucket:N", sort=IR_LABELS), y=alt.Y("Sigma bucket:N", sort=_labels(SIGMA_EDGES[cap])))
        heat = base.mark_rect().encode(
            color=alt.Color(f"{metric}:Q", scale=alt.Scale(scheme="redyellowgreen",
                                                          domainMid=50 if metric == "Success %" else 0)),
            tooltip=["Sigma bucket", "IR bucket", "Rows", alt.Tooltip("Success %:Q", format=".1f"),
                     alt.Tooltip("Avg excess 1Y:Q", format=".2%")])
        box = base.transform_filter("datum.Chosen").mark_rect(fill=None, stroke="black", strokeWidth=2)
        st.altair_chart(heat + box, width="stretch")
        st.caption("Black border = zone currently selected (manual mode).")

    # --- download
    st.download_button("⬇️ Download full details CSV", build_csv(details, yearly),
                       file_name=f"{cap.replace(' ', '_')}_zone_selection_{mode}.csv",
                       mime="text/csv", type="primary", width="stretch")

with tab2:
    st.info("Dashboard 2 — tell me what you want here and I'll build it.")