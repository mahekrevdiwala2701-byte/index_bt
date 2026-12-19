"""Gold / Smallcap 100 tab."""
from common import GOLD_GID, SMALLCAP_GID, show_ratio_tab


def render(oldest_first: bool) -> None:
    show_ratio_tab("Gold / Smallcap 100", GOLD_GID, SMALLCAP_GID, oldest_first)