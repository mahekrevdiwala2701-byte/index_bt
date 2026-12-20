"""Tab: index data (LargeCap, MidCap, SmallCap)"""
import streamlit as st

from common import LARGECAP_GID, MA_PERIOD, MIDCAP_GID, NAMES, SMALLCAP_GID, fit_line, load_index


def render(oldest_first: bool) -> None:
    gids = [LARGECAP_GID, MIDCAP_GID, SMALLCAP_GID]
    num = st.column_config.NumberColumn
    for col, gid in zip(st.columns(3), gids):
        with col:
            st.subheader(NAMES[gid])
            try:
                df = load_index(gid).copy()
            except Exception as e:
                st.error(f"Could not load {NAMES[gid]}: {e}")
                continue

            df[f"MA ({MA_PERIOD})"] = df["Close"].rolling(MA_PERIOD).mean()
            x, slope, intercept = fit_line(df["Close"])
            df["Slope"] = slope
            df["Intercept"] = intercept
            df["Regression line"] = intercept + slope * x
            df["Residual"] = df["Close"] - df["Regression line"]
            # slope / intercept / regression line / residual stay calculated, just not shown
            df = df.drop(columns=["Slope", "Intercept", "Regression line", "Residual"])
            st.dataframe(
                df.sort_values("Date", ascending=oldest_first),
                use_container_width=True,
                height=700,
                hide_index=True,
                column_config={
                    "Date": st.column_config.DateColumn(format="DD/MM/YYYY"),
                    **{c: num(format="%.2f") for c in df.columns if c != "Date"},
                },
            )