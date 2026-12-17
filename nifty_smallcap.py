"""Tab: Nifty / Nifty Smallcap"""
from common import LARGECAP_GID, SMALLCAP_GID, show_ratio_tab


def render(oldest_first: bool) -> None:
    # Ratio = first tab / second tab
    show_ratio_tab("Nifty100 / Nifty Smallcap100", LARGECAP_GID, SMALLCAP_GID, oldest_first)