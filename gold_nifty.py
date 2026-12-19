"""Gold / Nifty 100 tab."""
from common import GOLD_GID, LARGECAP_GID, show_ratio_tab


def render(oldest_first: bool) -> None:
    show_ratio_tab("Gold / Nifty 100", GOLD_GID, LARGECAP_GID, oldest_first)
