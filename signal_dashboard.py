"""Buy-Signal Weight Dashboard

Run with:   streamlit run signal_dashboard.py

What it does
------------
1. Reads one price file per asset (CSV with Date + Close). Optional Buy/Signal column.
2. Finds every BUY signal from the chosen start date (default 01-Apr-2018) up to the
   latest date.  Signals come from the file's Signal column or from an SMA crossover.
3. If several signals fire close together (same month / within N days) they are grouped
   into one cluster.
4. For each cluster it looks one year forward (e.g. 01-Apr-2018 -> 01-Apr-2019),
   measures each asset's return, and gives the highest return the highest weight.

Only results are shown.  The underlying price data is never displayed.
"""

from __future__ import annotations

import glob
import os
import re
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------------------
# Look & feel
# --------------------------------------------------------------------------------------
# Categorical colours, fixed order (same asset keeps the same colour everywhere).
PALETTE_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PALETTE_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
GOOD, BAD = "#0aac23", "#dc3c3d"

_ver = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:2])
STRETCH = {"width": "stretch"} if _ver >= (1, 50) else {"use_container_width": True}


def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def theme() -> dict:
    dark = is_dark()
    return {
        "palette": PALETTE_DARK if dark else PALETTE_LIGHT,
        "ink": "#efefef" if dark else "#191919",
        "muted": "#9c9c9c" if dark else "#666666",
        "grid": "#303030" if dark else "#e7e7e7",
        "axis": "#474747" if dark else "#c2c2c2",
        "surface": "#191919" if dark else "#ffffff",
        "neutral": "#7a7a7a",
    }


def style_fig(fig: go.Figure, th: dict, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=th["muted"], family="system-ui, -apple-system, Segoe UI, sans-serif", size=12),
        legend=dict(orientation="h", y=1.12, x=0, font=dict(color=th["ink"])),
        hoverlabel=dict(font_size=12),
    )
    fig.update_xaxes(showgrid=False, linecolor=th["axis"], tickcolor=th["axis"])
    fig.update_yaxes(gridcolor=th["grid"], zeroline=True, zerolinecolor=th["axis"], zerolinewidth=1)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, **STRETCH, config={"displaylogo": False})


# --------------------------------------------------------------------------------------
# Data loading (kept internal - never rendered)
# --------------------------------------------------------------------------------------
def _to_flag(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin(["1", "1.0", "true", "buy", "b", "yes", "y"])


def clean_frame(df: pd.DataFrame, dayfirst: bool) -> pd.DataFrame | None:
    cols = {c.lower().strip(): c for c in df.columns}
    dcol = next((cols[k] for k in ("date", "datetime", "timestamp", "time") if k in cols), None)
    ccol = next((cols[k] for k in ("close", "adj close", "adj_close", "close price", "price", "nav") if k in cols), None)
    if dcol is None or ccol is None:
        return None
    out = pd.DataFrame(
        {
            "Date": pd.to_datetime(df[dcol], errors="coerce", dayfirst=dayfirst),
            "Close": pd.to_numeric(df[ccol].astype(str).str.replace(",", "", regex=False), errors="coerce"),
        }
    )
    scol = next((cols[k] for k in ("signal", "buy", "buy_signal", "buysignal") if k in cols), None)
    if scol is not None:
        out["Signal"] = _to_flag(df[scol]).values
    out = out.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates("Date").set_index("Date")
    return out if len(out) > 5 else None


def asset_name(path_or_name: str) -> str:
    stem = os.path.splitext(os.path.basename(path_or_name))[0]
    stem = re.sub(r"[_\- ]?historical", "", stem, flags=re.I)
    stem = re.sub(r"[_\- ]?data$", "", stem, flags=re.I)
    return stem or os.path.basename(path_or_name)


def load_folder(folder: str, dayfirst: bool) -> dict[str, pd.DataFrame]:
    assets = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        try:
            df = clean_frame(pd.read_csv(path), dayfirst)
        except Exception:
            df = None
        if df is not None:
            assets[asset_name(path)] = df
    return assets


def load_uploads(files, dayfirst: bool) -> dict[str, pd.DataFrame]:
    assets = {}
    for f in files or []:
        try:
            df = clean_frame(pd.read_csv(f), dayfirst)
        except Exception:
            df = None
        if df is not None:
            assets[asset_name(f.name)] = df
    return assets


def demo_assets() -> dict[str, pd.DataFrame]:
    """Synthetic prices so the dashboard can be tried without any files."""
    idx = pd.bdate_range("2015-01-01", pd.Timestamp.today().normalize())
    rng = np.random.default_rng(7)
    out = {}
    for name, drift, vol in [("Gold", 0.0003, 0.008), ("LargeCap", 0.0004, 0.010),
                             ("MidCap", 0.0006, 0.013), ("SmallCap", 0.0007, 0.016)]:
        px = 100 * np.exp(np.cumsum(rng.normal(drift, vol, len(idx))))
        out[name] = pd.DataFrame({"Close": px}, index=idx.rename("Date"))
    return out


# --------------------------------------------------------------------------------------
# Signal + cluster + weight logic
# --------------------------------------------------------------------------------------
def buy_events(df: pd.DataFrame, mode: str, fast: int, slow: int) -> tuple[pd.DatetimeIndex, bool]:
    """Return (dates of fresh BUY signals, is the asset in 'buy' state on the last day)."""
    if mode == "file" and "Signal" in df:
        flag = df["Signal"].astype(bool)
        events = flag & ~flag.shift(1, fill_value=False)
        return df.index[events.values], bool(flag.iloc[-1])
    f = df["Close"].rolling(fast).mean()
    s = df["Close"].rolling(slow).mean()
    events = (f > s) & (f.shift(1) <= s.shift(1))          # fast SMA crosses above slow SMA
    in_buy = bool(f.iloc[-1] > s.iloc[-1]) if pd.notna(s.iloc[-1]) else False
    return df.index[events.values], in_buy


def group_clusters(events: list[tuple[pd.Timestamp, str]], window_days: int) -> list[list[tuple[pd.Timestamp, str]]]:
    """Group signals that fall within `window_days` of the first signal of the group.
    An asset appears only once per cluster (its first signal)."""
    clusters: list[list] = []
    cur: list = []
    start = None
    for d, a in sorted(events):
        if start is None or (d - start).days > window_days:
            if cur:
                clusters.append(cur)
            cur, start = [(d, a)], d
        elif all(a != x[1] for x in cur):
            cur.append((d, a))
    if cur:
        clusters.append(cur)
    return clusters


def price_on(series: pd.Series, ts: pd.Timestamp) -> tuple[pd.Timestamp | None, float]:
    """Last available close on or before ts."""
    i = series.index.searchsorted(ts, side="right") - 1
    if i < 0:
        return None, np.nan
    return series.index[i], float(series.iloc[i])


def make_weights(rets: pd.Series, method: str) -> pd.Series:
    n = len(rets)
    if n == 1:
        return pd.Series(1.0, index=rets.index)
    if method == "rank":
        rank = rets.rank(ascending=False, method="min")     # 1 = best return
        raw = n - rank + 1                                    # best gets n, worst gets 1
    elif method == "proportional":
        raw = rets.clip(lower=0)
        if raw.sum() == 0:
            raw = pd.Series(1.0, index=rets.index)
    else:
        raw = pd.Series(1.0, index=rets.index)
    return raw / raw.sum()


def analyse(assets, start, end, mode, fast, slow, window_days, months, basis, method):
    events, status = [], {}
    for name, df in assets.items():
        ev, in_buy = buy_events(df, mode, fast, slow)
        ev = ev[(ev >= start) & (ev <= end)]
        events += [(d, name) for d in ev]
        status[name] = {"in_buy": in_buy, "last_signal": ev.max() if len(ev) else pd.NaT, "signals": list(ev)}
    clusters = group_clusters(events, window_days)

    rows = []
    for cid, members in enumerate(clusters, start=1):
        anchor = members[0][0]
        part = []
        for d, a in members:
            s = assets[a]["Close"]
            entry_d = anchor if basis == "cluster" else d
            e_date, e_px = price_on(s, entry_d)
            target = entry_d + pd.DateOffset(months=months)
            last = s.index[-1]
            partial = target > last
            x_date, x_px = price_on(s, min(target, last))
            part.append(
                dict(cluster=cid, cluster_start=anchor, asset=a, signal_date=d, entry_date=e_date,
                     entry_px=e_px, exit_date=x_date, exit_px=x_px, target_date=target,
                     ret=x_px / e_px - 1 if e_px and not np.isnan(e_px) else np.nan, partial=partial)
            )
        p = pd.DataFrame(part).dropna(subset=["ret"])
        if p.empty:
            continue
        p["rank"] = p["ret"].rank(ascending=False, method="min").astype(int)
        p["weight"] = make_weights(p.set_index("asset")["ret"], method).values
        rows.append(p)

    detail = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if detail.empty:
        return detail, pd.DataFrame(), status

    summ = (
        detail.groupby("cluster")
        .apply(lambda g: pd.Series(
            dict(
                start=g["cluster_start"].iloc[0],
                last_signal=g["signal_date"].max(),
                n_assets=len(g),
                assets=", ".join(g.sort_values("rank")["asset"]),
                weighted=float((g["ret"] * g["weight"]).sum()),
                equal=float(g["ret"].mean()),
                best=g.sort_values("rank")["asset"].iloc[0],
                open=bool(g["partial"].any()),
                window_end=g["target_date"].max(),
            )), include_groups=False)
        .reset_index()
    )
    summ["edge"] = summ["weighted"] - summ["equal"]
    return detail, summ, status


# --------------------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------------------
def pct(x: float) -> str:
    return "–" if pd.isna(x) else f"{x * 100:+.1f}%"


def main() -> None:
    st.set_page_config(page_title="Buy-Signal Weight Dashboard", page_icon="📈", layout="wide")
    st.markdown(
        "<style>.block-container{padding-top:2rem;max-width:1300px}"
        "[data-testid=stMetricValue]{font-size:1.7rem}</style>",
        unsafe_allow_html=True,
    )
    th = theme()

    # ---------------- Sidebar ----------------
    sb = st.sidebar
    sb.header("Settings")
    sb.subheader("Data")
    src = sb.radio("Price files", ["Folder on this PC", "Upload CSV files"], horizontal=True)
    dayfirst = sb.checkbox("Dates are DD/MM/YYYY", value=True)
    assets: dict[str, pd.DataFrame] = {}
    if src == "Folder on this PC":
        folder = sb.text_input("Folder path", value=".", help="Every CSV with Date and Close columns is one asset.")
        assets = load_folder(folder, dayfirst)
    else:
        assets = load_uploads(sb.file_uploader("CSV files (Date, Close)", type="csv", accept_multiple_files=True), dayfirst)
    if not assets and sb.checkbox("Try with demo data (synthetic)", value=False):
        assets = demo_assets()
        sb.caption("⚠️ Demo data is randomly generated, not real prices.")
    if not assets:
        st.title("Buy-Signal Weight Dashboard")
        st.info("No price files found yet. Point the sidebar to a folder with CSV files "
                "(columns **Date**, **Close**), upload files, or tick the demo-data box.")
        st.stop()

    all_names = sorted(assets)
    colour = {n: th["palette"][i % len(th["palette"])] for i, n in enumerate(all_names)}  # fixed per asset
    chosen = sb.multiselect("Assets", all_names, default=all_names)
    if not chosen:
        st.warning("Select at least one asset.")
        st.stop()
    use = {n: assets[n] for n in chosen}

    first_d = min(d.index[0] for d in use.values()).date()
    last_d = max(d.index[-1] for d in use.values()).date()

    sb.subheader("Signals")
    start = pd.Timestamp(sb.date_input("Look for buy signals from", value=max(pd.Timestamp("2018-04-01").date(), first_d),
                                       min_value=first_d, max_value=last_d))
    end = pd.Timestamp(sb.date_input("…up to", value=last_d, min_value=first_d, max_value=last_d))
    has_file_signal = any("Signal" in d for d in use.values())
    mode_label = sb.radio("Buy signal source",
                          ["SMA crossover"] + (["Signal column in file"] if has_file_signal else []))
    mode = "file" if mode_label.startswith("Signal") else "sma"
    fast, slow = 50, 200
    if mode == "sma":
        c1, c2 = sb.columns(2)
        fast = c1.number_input("Fast SMA", 2, 400, 50)
        slow = c2.number_input("Slow SMA", 3, 600, 200)
        if fast >= slow:
            sb.error("Fast SMA must be smaller than slow SMA.")
            st.stop()

    sb.subheader("Grouping & weights")
    window_days = sb.slider("Signals within … days count as one cluster", 0, 90, 30,
                            help="Signals no more than this many days after the first one are grouped together.")
    months = sb.select_slider("Look forward", options=[3, 6, 9, 12, 18, 24, 36], value=12,
                              format_func=lambda m: f"{m // 12} yr" if m % 12 == 0 else f"{m} months")
    basis_label = sb.radio("Measure return from",
                           ["Cluster start date (same window for all)", "Each signal's own date"])
    basis = "cluster" if basis_label.startswith("Cluster") else "own"
    method_label = sb.radio("Weighting", ["Rank (best return = highest weight)",
                                          "Proportional to return (losers get 0)"])
    method = "rank" if method_label.startswith("Rank") else "proportional"

    detail, summ, status = analyse(use, start, end, mode, fast, slow, window_days, months, basis, method)

    # ---------------- Header ----------------
    st.title("Buy-Signal Weight Dashboard")
    st.caption(f"Buy signals from **{start:%d %b %Y}** to **{end:%d %b %Y}** · "
               f"signals within **{window_days} days** are grouped · "
               f"**{months // 12 if months % 12 == 0 else months} "
               f"{'yr' if months % 12 == 0 else 'months'}** forward return · "
               f"{'rank' if method == 'rank' else 'return-proportional'} weights")

    if summ.empty:
        st.info("No buy signals found in this period. Try an earlier start date or different SMA settings.")
        st.stop()

    closed = summ[~summ["open"]]

    # ---------------- KPIs ----------------
    k = st.columns(5)
    k[0].metric("Clusters", len(summ), help="Groups of buy signals that fired close together.")
    k[1].metric("Buy signals", int(summ["n_assets"].sum()))
    if len(closed):
        k[2].metric("Avg weighted return", pct(closed["weighted"].mean()))
        k[3].metric("vs equal weight", pct(closed["edge"].mean()),
                    help="Weighted return minus equal-weight return, averaged over completed clusters.")
        k[4].metric("Hit rate", f"{(closed['weighted'] > 0).mean() * 100:.0f}%",
                    help="Share of completed clusters with a positive weighted return.")
    else:
        for c, t in zip(k[2:], ["Avg weighted return", "vs equal weight", "Hit rate"]):
            c.metric(t, "–")
    if summ["open"].any():
        st.caption("Clusters marked **open** have not completed their forward window yet; "
                   "their return is measured to the latest date and they are left out of the averages above.")

    tab_over, tab_clu, tab_time, tab_now = st.tabs(["Overview", "Cluster detail", "Signal timeline", "Right now"])

    # ---------------- Overview ----------------
    with tab_over:
        labels = [f"{r.start:%d %b %y}" + (" (open)" if r.open else "") + f"<br>{r.n_assets} signal" + ("s" if r.n_assets > 1 else "")
                  for r in summ.itertuples()]
        fig = go.Figure()
        fig.add_bar(x=labels, y=summ["weighted"] * 100, name="Weighted", marker_color=th["palette"][0],
                    marker_cornerradius=4, customdata=np.c_[summ["assets"], summ["best"]],
                    hovertemplate="<b>Weighted</b> %{y:+.1f}%<br>Best: %{customdata[1]}<br>%{customdata[0]}<extra></extra>")
        fig.add_bar(x=labels, y=summ["equal"] * 100, name="Equal weight", marker_color=th["neutral"],
                    marker_cornerradius=4, hovertemplate="<b>Equal weight</b> %{y:+.1f}%<extra></extra>")
        fig.update_layout(barmode="group", bargap=0.35, yaxis_title="Forward return (%)")
        show(style_fig(fig, th, 400))

        out = summ.assign(
            Cluster=summ["start"].dt.strftime("%d %b %Y"),
            Signals=summ["n_assets"],
            Ranked=summ["assets"],
            Weighted=summ["weighted"] * 100,
            Equal=summ["equal"] * 100,
            Edge=summ["edge"] * 100,
            Status=np.where(summ["open"], "Open", "Complete"),
        )[["Cluster", "Signals", "Ranked", "Weighted", "Equal", "Edge", "Status"]]
        st.dataframe(
            out, hide_index=True, **STRETCH,
            column_config={
                "Ranked": st.column_config.TextColumn("Assets (best → worst)"),
                "Weighted": st.column_config.NumberColumn("Weighted return", format="%+.1f%%"),
                "Equal": st.column_config.NumberColumn("Equal-weight", format="%+.1f%%"),
                "Edge": st.column_config.NumberColumn("Weighted − equal", format="%+.1f%%"),
            },
        )
        st.download_button("Download results (CSV)",
                           detail.assign(weight_pct=detail["weight"] * 100, return_pct=detail["ret"] * 100)
                           [["cluster", "cluster_start", "asset", "signal_date", "entry_date", "exit_date",
                             "return_pct", "rank", "weight_pct", "partial"]].to_csv(index=False).encode(),
                           "signal_cluster_results.csv", "text/csv")

    # ---------------- Cluster detail ----------------
    with tab_clu:
        opts = {int(r.cluster): f"{r.start:%d %b %Y} · {r.n_assets} signal(s)" + (" · open" if r.open else "")
                for r in summ.itertuples()}
        cid = st.selectbox("Cluster", list(opts), index=len(opts) - 1, format_func=opts.get)
        g = detail[detail["cluster"] == cid].sort_values("rank")
        row = summ[summ["cluster"] == cid].iloc[0]
        m = st.columns(4)
        m[0].metric("Weighted return", pct(row["weighted"]))
        m[1].metric("Equal-weight return", pct(row["equal"]))
        m[2].metric("Best asset", row["best"])
        m[3].metric("Forward window ends", f"{row['window_end']:%d %b %Y}")

        left, right = st.columns(2)
        with left:
            st.markdown("**Weights**")
            f1 = go.Figure(go.Bar(
                y=g["asset"], x=g["weight"] * 100, orientation="h",
                marker_color=[colour[a] for a in g["asset"]], marker_cornerradius=4,
                text=[f"{w * 100:.0f}%" for w in g["weight"]], textposition="outside", cliponaxis=False,
                textfont=dict(color=th["ink"]),
                hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
            f1.update_yaxes(autorange="reversed", showgrid=False)
            f1.update_xaxes(range=[0, max(100, g["weight"].max() * 100 * 1.15)], title="Weight (%)")
            show(style_fig(f1, th, 60 + 52 * len(g)))
        with right:
            st.markdown("**Forward return**")
            f2 = go.Figure(go.Bar(
                y=g["asset"], x=g["ret"] * 100, orientation="h",
                marker_color=[colour[a] for a in g["asset"]], marker_cornerradius=4,
                text=[f"{r * 100:+.1f}%" for r in g["ret"]], textposition="outside", cliponaxis=False,
                textfont=dict(color=th["ink"]),
                hovertemplate="%{y}: %{x:+.1f}%<extra></extra>"))
            f2.update_yaxes(autorange="reversed", showgrid=False)
            f2.update_xaxes(title="Return (%)")
            show(style_fig(f2, th, 60 + 52 * len(g)))

        tbl = pd.DataFrame({
            "Rank": g["rank"], "Asset": g["asset"],
            "Signal date": g["signal_date"].dt.strftime("%d %b %Y"),
            "Measured": g["entry_date"].dt.strftime("%d %b %Y") + " → " + g["exit_date"].dt.strftime("%d %b %Y"),
            "Return": g["ret"] * 100, "Weight": g["weight"] * 100,
            "Status": np.where(g["partial"], "Open", "Complete"),
        })
        st.dataframe(tbl, hide_index=True, **STRETCH, column_config={
            "Return": st.column_config.NumberColumn(format="%+.1f%%"),
            "Weight": st.column_config.NumberColumn(format="%.1f%%"),
        })

    # ---------------- Timeline ----------------
    with tab_time:
        st.caption("Each line is rebased to 100 at the start date. Triangles mark buy signals.")
        fig = go.Figure()
        for name, df in use.items():
            s = df["Close"]
            s = s[s.index >= start]
            if s.empty:
                continue
            reb = s / s.iloc[0] * 100
            fig.add_scatter(x=reb.index, y=reb.values, mode="lines", name=name,
                            line=dict(color=colour[name], width=1.8),
                            hovertemplate=f"<b>{name}</b> %{{y:.0f}}<extra></extra>")
            sig = [d for d in status[name]["signals"] if d in reb.index]
            if sig:
                fig.add_scatter(x=sig, y=reb.loc[sig].values, mode="markers", name=f"{name} buy",
                                showlegend=False,
                                marker=dict(symbol="triangle-up", size=11, color=colour[name],
                                            line=dict(color=th["surface"], width=2)),
                                hovertemplate=f"<b>{name} BUY</b><br>%{{x|%d %b %Y}}<extra></extra>")
        fig.update_layout(hovermode="x unified", yaxis_title="Rebased to 100")
        show(style_fig(fig, th, 460))

    # ---------------- Right now ----------------
    with tab_now:
        st.caption(f"Status on the latest data date ({last_d:%d %b %Y}).")
        rows = []
        for name, df in use.items():
            stt = status[name]
            ls = stt["last_signal"]
            since = (df.index[-1] - ls).days if pd.notna(ls) else None
            chg = df["Close"].iloc[-1] / price_on(df["Close"], ls)[1] - 1 if pd.notna(ls) else np.nan
            rows.append({
                "Asset": name,
                "Now": "🟢 Buy trend" if stt["in_buy"] else "⚪ No buy trend",
                "Last buy signal": ls.strftime("%d %b %Y") if pd.notna(ls) else "–",
                "Days since": since,
                "Move since signal": chg * 100 if pd.notna(chg) else None,
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH,
                     column_config={"Move since signal": st.column_config.NumberColumn(format="%+.1f%%")})

        latest = summ.iloc[-1]
        lg = detail[detail["cluster"] == latest["cluster"]].sort_values("rank")
        st.markdown(f"**Most recent cluster** ({latest['start']:%d %b %Y}"
                    f"{', forward window still open' if latest['open'] else ''})")
        if latest["open"]:
            st.caption(f"Weights below use returns so far; the window ends {latest['window_end']:%d %b %Y}, "
                       "so they can still change.")
        cols = st.columns(len(lg))
        for c, r in zip(cols, lg.itertuples()):
            extra = {"border": True} if _ver >= (1, 40) else {}
            c.metric(r.asset, f"{r.weight * 100:.0f}%", f"{r.ret * 100:+.1f}% return", **extra)


if __name__ == "__main__":
    main()