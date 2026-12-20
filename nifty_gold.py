"""Nifty 100 / Gold tab."""
from common import GOLD_GID, LARGECAP_GID, show_ratio_tab


def render(oldest_first: bool) -> None:
    # Ratio = first / second = Nifty / Gold
    show_ratio_tab("Nifty 100 / Gold", LARGECAP_GID, GOLD_GID, oldest_first)