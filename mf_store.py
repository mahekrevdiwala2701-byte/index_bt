"""Saved history of every scheme, used by MF Portfolio and MF Zone Pivots.

Reading ~170 CSV files and working out sigma and the 1 / 2 year results of every scheme on every
weekday is the slow part, and it does not depend on the dates picked on the page. So it is done
once and saved in data_store/. Changing a date only filters this saved table.

  data_store/<LC|MC|SC>_whole.parquet   Date, Scheme, IR, Sigma, excess return over the next 1Y / 2Y
  data_store/<LC|MC|SC>_known.parquet   the same, but sigma uses only the IR known on that day
  data_store/<LC|MC|SC>_nav.parquet     NAV of every scheme
  data_store/meta.json                  fingerprint of the CSV files the tables were made from

python p2.py rebuilds it after the daily download. If the CSV files changed in any other way, the
app notices (the fingerprint is made from their contents) and rebuilds it by itself.
To rebuild by hand:  python mf_store.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import mf_rank

STORE = Path(__file__).resolve().parent / "data_store"
VERSION = 1                                     # raise this when the calculation below changes
EXCESS1, EXCESS2 = "Scheme − Bench 1Y", "Scheme − Bench 2Y"
BASES = {False: "whole", True: "known"}


# ---------------------------------------------------------------- calculation

def no_repeats(s: pd.Series) -> pd.Series:
    return s[~s.index.duplicated(keep="last")]


def ir_and_sigma(v: pd.Series, days: pd.DatetimeIndex, known_then: bool) -> pd.DataFrame:
    """Same IR and sigma as mf_rank.scheme_rows, without its slow day-by-day BUY signal loop."""
    sd = v.expanding(min_periods=2).std() if known_then else pd.Series(v.std(), index=v.index)
    pos = np.searchsorted(v.index.values, days.values, side="right") - 1
    last = np.clip(pos, 0, None)
    fresh = (pos >= 0) & ((days.values - v.index.values[last]) <= np.timedelta64(mf_rank.STALE_DAYS, "D"))
    out = pd.DataFrame({"IR": v.to_numpy(float)[last], "Sigma": sd.to_numpy(float)[last]}, index=days)
    return out[fresh & (out["Sigma"].to_numpy() > 0)]


def calculate(category: str) -> dict:
    """{"whole": table, "known": table, "nav": one column per scheme} from the CSV files."""
    irs, navs, bench = mf_rank.load_category(category)
    irs = {n: no_repeats(v) for n, v in irs.items()}
    navs = {n: no_repeats(v) for n, v in navs.items()}
    days = pd.bdate_range("2007-04-02", max(v.index[-1] for v in irs.values() if len(v)))
    bench_ret = {y: mf_rank.forward_returns(bench, days, y)[1] for y in (1, 2)}
    parts = {b: [] for b in BASES.values()}
    for name, v in irs.items():
        if len(v) < 2:
            continue
        excess = {y: mf_rank.forward_returns(navs[name], days, y)[1] - bench_ret[y] for y in (1, 2)}
        for known_then, b in BASES.items():
            r = ir_and_sigma(v, days, known_then)
            if r.empty:
                continue
            pos = days.get_indexer(r.index)
            parts[b].append(pd.DataFrame({
                "Date": r.index, "Scheme": name, "IR": r["IR"].to_numpy(), "Sigma": r["Sigma"].to_numpy(),
                EXCESS1: excess[1][pos], EXCESS2: excess[2][pos]}))
    out = {b: pd.concat(p, ignore_index=True) for b, p in parts.items()}
    out["nav"] = pd.concat(navs, axis=1).sort_index()
    return out


# ---------------------------------------------------------------- files

def fingerprint() -> str:
    """Made from the contents of every file the tables come from."""
    h = hashlib.sha256(str(VERSION).encode())
    for folder in (mf_rank.IR_DIR, mf_rank.NAV_DIR):
        for path in sorted(folder.glob("*/*.csv")):
            h.update(path.relative_to(folder.parent).as_posix().encode())
            h.update(path.read_bytes())
    return h.hexdigest()


def _path(category: str, table: str) -> Path:
    return STORE / f"{mf_rank.SHORT[category]}_{table}.parquet"


def _save(tables: dict, mark: str) -> None:
    STORE.mkdir(exist_ok=True)
    meta = STORE / "meta.json"
    meta.unlink(missing_ok=True)                # a half-written store is never used
    for category, group in tables.items():
        for name, t in group.items():
            tmp = _path(category, name).with_suffix(".tmp")
            t.to_parquet(tmp, index=name == "nav")
            tmp.replace(_path(category, name))
    meta.write_text(json.dumps({"fingerprint": mark}), encoding="utf-8")


def load() -> dict:
    """{category: {"whole", "known", "nav"}} from data_store/, rebuilt first if the CSV files changed."""
    mark = fingerprint()
    try:
        if json.loads((STORE / "meta.json").read_text(encoding="utf-8"))["fingerprint"] == mark:
            return {c: {t: pd.read_parquet(_path(c, t)) for t in (*BASES.values(), "nav")}
                    for c in mf_rank.CATEGORIES}
    except (OSError, ValueError, KeyError):     # not built yet, or damaged: build it again
        pass
    tables = {c: calculate(c) for c in mf_rank.CATEGORIES}
    try:
        _save(tables, mark)
    except OSError as e:                        # e.g. read-only folder: still works, just not saved
        print(f"data_store could not be saved: {e}")
    return tables


if __name__ == "__main__":
    rows = {c: len(t["whole"]) for c, t in load().items()}
    print(f"MF history saved in {STORE}: {rows} rows")