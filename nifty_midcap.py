"""Tab: Nifty / Nifty Midcap"""
from common import LARGECAP_GID, MIDCAP_GID, show_ratio_tab


def render(oldest_first: bool) -> None:
    # Ratio = first tab / second tab
    show_ratio_tab("Nifty 100 / Nifty Midcap 100", LARGECAP_GID, MIDCAP_GID, oldest_first)