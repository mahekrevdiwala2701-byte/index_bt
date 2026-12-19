"""Gold / Midcap 100 tab."""
from common import GOLD_GID, MIDCAP_GID, show_ratio_tab


def render(oldest_first: bool) -> None:
    show_ratio_tab("Gold / Midcap 100", GOLD_GID, MIDCAP_GID, oldest_first)