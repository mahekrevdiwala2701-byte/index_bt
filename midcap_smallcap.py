"""Tab: Midcap / Smallcap"""
from common import MIDCAP_GID, SMALLCAP_GID, show_ratio_tab


def render(oldest_first: bool) -> None:
    # Ratio = first tab / second tab
    show_ratio_tab("Midcap 100 / Smallcap 100", MIDCAP_GID, SMALLCAP_GID, oldest_first)