"""Internal app with every tab (not for clients). Run with: streamlit run admin_app.py"""
import streamlit as st

st.set_page_config(page_title="Index Data", layout="wide")

import dashboard  # noqa: E402
import index_data  # noqa: E402
import midcap_gold  # noqa: E402
import midcap_smallcap  # noqa: E402
import nifty_gold  # noqa: E402
import nifty_midcap  # noqa: E402
import nifty_smallcap  # noqa: E402
import smallcap_gold  # noqa: E402
import portfolio  # noqa: E402
import dashboard_copy  # noqa: E402
import portfolio_copy  # noqa: E402
import mf_rank  # noqa: E402
import mf_zone  # noqa: E402
import mf_portfolio  # noqa: E402
import mf_backend  # noqa: E402

order = st.radio("Date order", ["Oldest first", "Newest first"], horizontal=True)
oldest_first = order == "Oldest first"

PAGES = {
    # MF Strategy tab is hidden. To show it again: add "import mf_dashboard  # noqa: E402"
    # above and put  "MF Strategy": mf_dashboard,  back as the first line in this dict.
    "Signal Dashboard": dashboard,
    "Portfolio": portfolio,
    "MF Portfolio": mf_portfolio,
    "MF Backend": mf_backend,
    "MF Zone Pivots": mf_zone,
    "MF Daily Rank": mf_rank,
    "Midcap / Smallcap": midcap_smallcap,
    "Nifty / Nifty Midcap": nifty_midcap,
    "Nifty / Nifty Smallcap": nifty_smallcap,
    "Nifty / Gold": nifty_gold,
    "Midcap / Gold": midcap_gold,
    "Smallcap / Gold": smallcap_gold,
    "Index Data": index_data,
    "Signal Dashboard_copy": dashboard_copy,
    "Portfolio_copy": portfolio_copy,
}

# Only the chosen page is loaded, so a slow or broken page cannot leave the others blank.
name = st.radio("Page", list(PAGES), horizontal=True, key="page")
st.divider()
try:
    with st.spinner(f"Loading {name}..."):
        PAGES[name].render(oldest_first)
except Exception as e:                                           # noqa: BLE001
    st.error(f"{name} could not be loaded. The details are below.")
    st.exception(e)