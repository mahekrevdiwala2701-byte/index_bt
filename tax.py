"""Capital gains tax, used by every page. Change a rate here and all pages change.

Rules
  1. Tax is paid on the day of the sale, from the money of the sale: gain x rate. Only the rest is invested again.
  2. Units held for more than 1 year pay LONG_TERM, all others pay SHORT_TERM.
  3. Units bought first are sold first (FIFO). Every purchase keeps its own date and price.
  4. A sale at a loss pays no tax. The loss is not used to lower the tax on other gains.
  5. Every value shown is after tax: what is left if everything is sold on that day. So a line that never sells
     (Nifty 100 TRI, Nifty 500 TRI, ...) is compared fairly with a portfolio that pays tax on the way.
Cash pays no tax. Not counted: the yearly tax-free amount for long-term gains, cess and surcharge.
"""
import numpy as np
import pandas as pd

LONG_TERM = 0.125           # held for more than 1 year
SHORT_TERM = 0.2         # held for 1 year or less
YEAR = pd.DateOffset(years=1)
TEXT = f"Tax on gains is deducted: {LONG_TERM * 100:g}% for units held more than 1 year, {SHORT_TERM * 100:g}% for 1 year or less"


def rate(bought, day):
    """Tax rate of units bought on one date and sold on another. Either one can be a list of dates."""
    long_after = (pd.DatetimeIndex(np.atleast_1d(bought)) + YEAR).to_numpy()
    out = np.where(pd.DatetimeIndex(np.atleast_1d(day)).to_numpy() > long_after, LONG_TERM, SHORT_TERM)
    return float(out[0]) if np.ndim(day) == 0 and np.ndim(bought) == 0 else out


def multiple(growth, bought, day):
    """What 1 rupee became after tax. growth = value / money invested, before tax."""
    return growth - rate(bought, day) * np.maximum(growth - 1, 0)


def with_tax(value: pd.Series, total) -> pd.Series:
    """Attach the total tax so far (paid on past sales + due if all is sold that day) to a value line, for the graphs."""
    value.attrs["tax"] = tuple(float(x) for x in total)
    return value


def total_tax(value: pd.Series) -> pd.Series:
    """The total tax so far behind an after-tax value line, on every day of it."""
    return pd.Series(value.attrs["tax"], index=value.index)


def after_tax(value: pd.Series, invested: float) -> pd.Series:
    """Value after tax of money put in on the first day of the series and never touched."""
    net = pd.Series(invested * multiple(value.to_numpy(float) / invested, value.index[0], value.index), index=value.index)
    return with_tax(net, value - net)


class Lots:
    """The purchases of one holding that are not sold yet, oldest first: [date, units, cost of one unit]."""

    def __init__(self):
        self.buys = []

    @property
    def units(self) -> float:
        return sum(u for _, u, _ in self.buys)

    def buy(self, day, units: float, money: float) -> None:
        if units > 0:
            self.buys.append([day, units, money / units])

    def _parts(self, units: float) -> list:
        """[(purchase, units taken from it)], oldest first."""
        out = []
        for b in self.buys:
            if units <= 0:
                break
            take = min(units, b[1])
            out.append((b, take))
            units -= take
        return out

    def tax(self, day, units: float, price: float) -> tuple:
        """(gain, tax, "Long term" / "Short term" / "Both") if this many units are sold. price = after trading cost."""
        gain = tax = 0.0
        terms = set()
        for (bought, _, cost), n in self._parts(units):
            g = n * (price - cost)
            gain += g
            tax += max(g, 0.0) * rate(bought, day)
            terms.add("Long term" if day > bought + YEAR else "Short term")
        return gain, tax, terms.pop() if len(terms) == 1 else "Both" if terms else ""

    def sell(self, day, units: float, price: float) -> tuple:
        result = self.tax(day, units, price)
        for b, n in self._parts(units):
            b[1] -= n
        self.buys = [b for b in self.buys if b[1] > 1e-9 * max(1.0, units)]
        return result

    def due(self, day, price: float) -> float:
        """Tax if everything is sold on this day."""
        return sum(max(u * (price - c), 0.0) * rate(d, day) for d, u, c in self.buys)