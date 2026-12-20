"""Midcap 100 / Gold tab."""
from common import GOLD_GID, MIDCAP_GID, show_ratio_tab


def render(oldest_first: bool) -> None:
    # Ratio = first / second = Midcap / Gold
    show_ratio_tab("Midcap 100 / Gold", MIDCAP_GID, GOLD_GID, oldest_first)