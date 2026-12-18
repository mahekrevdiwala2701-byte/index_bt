"""Run with: streamlit run app.py"""
import streamlit as st

import dashboard
import index_data
import midcap_smallcap
import nifty_midcap
import nifty_smallcap

st.set_page_config(page_title="Index Data", layout="wide")

order = st.radio("Date order", ["Oldest first", "Newest first"], horizontal=True)
oldest_first = order == "Oldest first"

PAGES = {
    "Signal Dashboard": dashboard,
    "Midcap / Smallcap": midcap_smallcap,
    "Nifty / Nifty Midcap": nifty_midcap,
    "Nifty / Nifty Smallcap": nifty_smallcap,
    "Index Data": index_data,
}

for tab, page in zip(st.tabs(list(PAGES)), PAGES.values()):
    with tab:
        page.render(oldest_first)