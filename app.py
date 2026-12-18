"""Run with: streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="Index Data", layout="wide")

import dashboard  # noqa: E402
import index_data  # noqa: E402
import mf_dashboard  # noqa: E402
import midcap_smallcap  # noqa: E402
import nifty_midcap  # noqa: E402
import nifty_smallcap  # noqa: E402

order = st.radio("Date order", ["Oldest first", "Newest first"], horizontal=True)
oldest_first = order == "Oldest first"

PAGES = {
    "MF Strategy": mf_dashboard,
    "Signal Dashboard": dashboard,
    "Midcap / Smallcap": midcap_smallcap,
    "Nifty / Nifty Midcap": nifty_midcap,
    "Nifty / Nifty Smallcap": nifty_smallcap,
    "Index Data": index_data,
}

for tab, page in zip(st.tabs(list(PAGES)), PAGES.values()):
    with tab:
        page.render(oldest_first)