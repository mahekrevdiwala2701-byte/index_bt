"""Run with: streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="Index Data", layout="wide")

import dashboard  # noqa: E402
import gold_midcap  # noqa: E402
import gold_nifty  # noqa: E402
import gold_smallcap  # noqa: E402
import index_data  # noqa: E402
import midcap_smallcap  # noqa: E402
import nifty_midcap  # noqa: E402
import nifty_smallcap  # noqa: E402
import portfolio  # noqa: E402

order = st.radio("Date order", ["Oldest first", "Newest first"], horizontal=True)
oldest_first = order == "Oldest first"

PAGES = {
    # MF Strategy tab is hidden. To show it again: add "import mf_dashboard  # noqa: E402"
    # above and put  "MF Strategy": mf_dashboard,  back as the first line in this dict.
    "Signal Dashboard": dashboard,
    "Portfolio": portfolio,
    "Midcap / Smallcap": midcap_smallcap,
    "Nifty / Nifty Midcap": nifty_midcap,
    "Nifty / Nifty Smallcap": nifty_smallcap,
    "Gold / Nifty": gold_nifty,
    "Gold / Midcap": gold_midcap,
    "Gold / Smallcap": gold_smallcap,
    "Index Data": index_data,
}

for tab, page in zip(st.tabs(list(PAGES)), PAGES.values()):
    with tab:
        page.render(oldest_first)