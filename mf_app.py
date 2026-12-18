"""Mutual Funds page (BUY / SELL signals, scheme rank, IR, Sharpe, recovery).

Run with: streamlit run mf_app.py
"""
import streamlit as st

st.set_page_config(page_title="Mutual Funds", page_icon="📊", layout="wide", initial_sidebar_state="collapsed")

import src.ui as ui  # noqa: E402 (must come after set_page_config)

# This project has only the Mutual Funds page, so the page switcher in the top bar lists only that one.
ui.PAGES = {"mf": ui.PAGES["mf"]}

from src.mf_page import render_mf_page  # noqa: E402

ui.apply_custom_css()
st.session_state["_panel_n"] = 0  # panel() numbering starts fresh on every run
render_mf_page({}, {})