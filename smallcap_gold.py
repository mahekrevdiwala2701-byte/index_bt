"""Smallcap 100 / Gold tab."""
from common import GOLD_GID, SMALLCAP_GID, show_ratio_tab


def render(oldest_first: bool) -> None:
    # Ratio = first / second = Smallcap / Gold
    show_ratio_tab("Smallcap 100 / Gold", SMALLCAP_GID, GOLD_GID, oldest_first)