"""Information ratio (IR) of every Large / Mid / Small Cap scheme, saved to files. Nothing is displayed.

python p2.py runs this automatically after downloading the NAVs.
To recalculate IR without downloading:  python ir_store.py

Same method as the IR Google Sheets. For each date, with window = same date one year earlier
(or the last trading day before it):
  growth difference = LN(NAV / previous NAV) - LN(index / previous index)
  TE     = SQRT(STDEV.P(growth difference over the window)) x 252
  Excess = (fund 1Y return - index 1Y return) x 100
  IR     = Excess / TE x 100
Index (Total Return Index, from data/, written by download_tri.py):
Large Cap -> Nifty 100 TRI, Mid Cap -> Nifty Midcap 100 TRI, Small Cap -> Nifty Smallcap 100 TRI.
Dates without an index close are left out.

Input : data_regular/<Category>/<scheme> (<AMFI code>).csv    (written by p2.py)
Output: data_ir/<Category>/<scheme> (<AMFI code>).csv        one row per date
        data_ir/ir_summary.csv                               latest IR, average IR, SD of IR per scheme
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
NAV_DIR = ROOT / "data_regular"
IR_DIR = ROOT / "data_ir"
TRI_DIR = ROOT / "data"

# category -> benchmark TRI file
BENCHMARKS = {
    "Large Cap": "nifty100_tri.csv",
    "Mid Cap": "midcap100_tri.csv",
    "Small Cap": "smallcap100_tri.csv",
}
COLUMNS = ["NAV", "Index", "TE", "Fund return 1Y", "Index return 1Y", "Excess %", "IR"]


def scheme_code(name: str):
    m = re.search(r"\((\d+)\)$", name)
    return m.group(1) if m else None


def load_benchmark(category: str) -> pd.Series:
    path = TRI_DIR / BENCHMARKS[category]
    d = pd.read_csv(path)
    s = pd.Series(pd.to_numeric(d["TRI"], errors="coerce").to_numpy(),
                  index=pd.to_datetime(d["Date"], format="%Y-%m-%d"))
    s = s[s > 0]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if len(s) < 1000:
        raise ValueError(f"{path.name}: only {len(s)} valid rows. Run download_tri.py")
    return s


def load_nav(path: Path) -> pd.Series:
    d = pd.read_csv(path)
    s = pd.Series(pd.to_numeric(d["NAV"], errors="coerce").to_numpy(),
                  index=pd.to_datetime(d["Date"], format="%Y-%m-%d"))
    s = s[s > 0]
    return s[~s.index.duplicated(keep="last")].sort_index()


def calculate_ir(nav: pd.Series, index: pd.Series) -> pd.DataFrame:
    """Daily table with the columns above. IR is blank for the first year."""
    df = pd.concat([nav.rename("NAV"), index.rename("Index")], axis=1, join="inner").sort_index()
    df.index.name = "Date"
    n = len(df)
    out = {c: np.full(n, np.nan) for c in COLUMNS[2:]}
    if n:
        dates = df.index
        fund, idx = df["NAV"].to_numpy(float), df["Index"].to_numpy(float)
        diff = np.full(n, np.nan)
        diff[1:] = np.diff(np.log(fund)) - np.diff(np.log(idx))
        year_ago = dates - pd.DateOffset(years=1)
        base = dates.searchsorted(year_ago, side="right") - 1      # row of the date 1 year earlier
        for i in np.flatnonzero(base >= 0):
            b = base[i]
            te = np.sqrt(np.std(diff[b + 1:i + 1])) * 252
            rf, ri = fund[i] / fund[b] - 1, idx[i] / idx[b] - 1
            excess = (rf - ri) * 100
            values = (te, rf, ri, excess, excess / te * 100 if te > 0 else np.nan)
            for c, v in zip(COLUMNS[2:], values):
                out[c][i] = v
    return df.assign(**out)


def save(df: pd.DataFrame, path: Path, **kwargs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, date_format="%Y-%m-%d", encoding="utf-8", **kwargs)
    tmp.replace(path)


def main() -> None:
    benchmarks = {category: load_benchmark(category) for category in BENCHMARKS}
    summary, failed = [], []
    for category, index in benchmarks.items():
        for path in sorted((NAV_DIR / category).glob("*.csv")):
            try:
                df = calculate_ir(load_nav(path), index)
            except (ValueError, KeyError) as e:
                print(f"  failed: {path.name}: {e}")
                failed.append(f"{category} / {path.stem}")
                continue
            save(df.round(8), IR_DIR / category / path.name)
            for old in (IR_DIR / category).glob(f"*({scheme_code(path.stem)}).csv"):
                if old.name.lower() != path.name.lower():    # the fund was renamed
                    old.unlink()
            ir = df["IR"].dropna()
            summary.append({
                "Category": category, "Scheme": path.stem, "Code": scheme_code(path.stem),
                "First date": df.index.min(), "Latest date": df.index.max(),
                "IR (latest)": ir.iloc[-1] if len(ir) else np.nan,
                "avg IR": ir.mean(), "SD of IR": ir.std(), "IR days": len(ir),
                "Status": "OK" if len(ir) else "Less than 1 year of data"})
    table = pd.DataFrame(summary)
    for new, col in (("Rank (avg IR)", "avg IR"), ("Rank (latest IR)", "IR (latest)")):
        table[new] = table.groupby("Category")[col].rank(ascending=False, method="min").astype("Int64")
    table[["IR (latest)", "avg IR", "SD of IR"]] = table[["IR (latest)", "avg IR", "SD of IR"]].round(6)
    save(table, IR_DIR / "ir_summary.csv", index=False)
    print(f"IR saved for {len(table)} schemes in {IR_DIR}: {table['Category'].value_counts().to_dict()}")
    if failed:
        print(f"{len(failed)} failed: {failed}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()