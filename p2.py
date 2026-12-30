"""Daily job: download the NAV history of Regular Growth Large, Mid and Small Cap funds,
then calculate their information ratio (IR).

Run:  python p2.py     (once a day; ir_store.py must be in the same folder)

NAVs -> data_regular/<Category>/<scheme> (<code>).csv
IR   -> data_ir/<Category>/<scheme> (<code>).csv  and  data_ir/ir_summary.csv
"""
import csv
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

import download_tri
import ir_store

LIST_URL = "https://portal.amfiindia.com/spages/NAVAll.txt"  # today's scheme list
HISTORY_URL = "https://api.mfapi.in/mf/{}"                   # full NAV history (can be days late)
RECENT_URL = "https://portal.amfiindia.com/DownloadNAVHistoryReport_Po.aspx?frmdt={}&todt={}"
RECENT_DAYS = 15                                             # these days are also taken from AMFI
DATA = Path(__file__).resolve().parent / "data_regular"
CATEGORIES = {"Equity Scheme - Large Cap Fund": "Large Cap",
              "Equity Scheme - Mid Cap Fund": "Mid Cap",
              "Equity Scheme - Small Cap Fund": "Small Cap"}
SKIP_WORDS = ("direct", "idcw", "dividend", "bonus",
              "income distribution", "payout", "reinvest")


# funds the name filter misses: AMFI codes taken from your IR sheets
EXTRA = {
    "Large Cap": {"Axis": "112277", "Canara Robeco": "113221", "HSBC": "101594",
                  "Invesco India": "112098", "Mirae Asset": "107578", "Sundaram": "148504"},
    "Mid Cap": {"Bandhan": "150402", "Canara Robeco": "150816", "HSBC": "151034",
                "ICICI Prudential": "102528", "Invesco India": "105503", "Kotak": "104908",
                "Mirae Asset": "147479"},
    "Small Cap": {"Axis": "125350", "Canara Robeco": "146127", "HSBC": "151133",
                  "ICICI Prudential": "106823", "Invesco India": "145139",
                  "Mirae Asset": "153198", "UTI": "148617"},
}


def get(url):
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(5)


def amfi_navs(text):
    """{scheme code: {date: NAV}} from an AMFI file. Columns are found by their heading."""
    navs, header = {}, None
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(";")]
        if parts[0] == "Scheme Code":
            header = parts
        elif header and len(parts) == len(header):
            row = dict(zip(header, parts))
            try:
                day = datetime.strptime(row["Date"], "%d-%b-%Y").date().isoformat()
                if float(row["Net Asset Value"]) > 0:
                    navs.setdefault(row["Scheme Code"], {})[day] = row["Net Asset Value"]
            except ValueError:  # "N.A."
                continue
    return navs


def recent_navs(list_text):
    """Latest NAVs straight from AMFI, because mfapi.in is sometimes days late."""
    navs = amfi_navs(list_text)
    today = date.today()
    start = today - timedelta(days=RECENT_DAYS)
    try:
        url = RECENT_URL.format(start.strftime("%d-%b-%Y"), today.strftime("%d-%b-%Y"))
        for code, days in amfi_navs(get(url).content.decode("utf-8-sig", errors="replace")).items():
            navs.setdefault(code, {}).update(days)
    except requests.RequestException as e:
        print(f"AMFI recent history failed, only the latest day is used: {e}")
    return navs


def saved_navs(category, code):
    """{date: NAV} already on disk, so a day once saved is never lost."""
    rows = {}
    for path in (DATA / category).glob(f"*({code}).csv"):
        with path.open(newline="", encoding="utf-8") as f:
            rows.update((r["Date"], r["NAV"]) for r in csv.DictReader(f))
    return rows


def find_schemes(text):
    """Regular + Growth schemes under the three category headings."""
    lines = text.splitlines()
    header = lines[0].split(";")
    schemes, category = [], None
    for line in lines[1:]:
        if "Schemes(" in line:  # a new category starts
            category = next((v for k, v in CATEGORIES.items() if k in line), None)
            continue
        parts = line.split(";")
        if category is None or len(parts) != len(header):
            continue
        row = dict(zip(header, (p.strip() for p in parts)))
        text = f"{row['Scheme Name']} {row['Plan']} {row['Option']}".lower()
        # not "direct" means Regular: some Regular plans don't say "regular"
        if "growth" in text and not any(w in text for w in SKIP_WORDS):
            schemes.append((category, row["Scheme Code"], row["Scheme Name"]))
    return schemes


def write(path, header, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *rows])
    tmp.replace(path)


def main():
    list_text = get(LIST_URL).content.decode("utf-8-sig", errors="replace")
    schemes = find_schemes(list_text)
    if not schemes:
        raise RuntimeError("No schemes found, files not changed")
    found = {code for _, code, _ in schemes}
    for category, funds in EXTRA.items():
        for amc, code in funds.items():
            if code not in found:
                schemes.append((category, code, f"{amc} {category} Fund"))
    print(f"{len(schemes)} schemes found", flush=True)

    recent = recent_navs(list_text)
    results, failed = [], []
    for n, (category, code, name) in enumerate(schemes, 1):
        print(f"{n}/{len(schemes)} {name}", flush=True)
        try:
            reply = get(HISTORY_URL.format(code)).json()
            data = reply["data"]
            if code in EXTRA[category].values():  # show the real name, to check the code
                print(f"  {code} = {reply.get('meta', {}).get('scheme_name')}")
            history = {datetime.strptime(d["date"], "%d-%m-%Y").date().isoformat(): d["nav"] for d in data}
        except (requests.RequestException, ValueError, KeyError) as e:
            history = {}
            print(f"  mfapi failed: {e}")
        old = saved_navs(category, code)
        if history or old:  # never start a new file from AMFI's few recent days only
            merged = {**old, **history}
            for day, nav in recent.get(code, {}).items():
                merged.setdefault(day, nav)  # AMFI fills only the days that are missing
            rows = sorted(merged.items())
            print(f"  up to {rows[-1][0]} (mfapi: {max(history, default='no data')})")
            results.append((category, code, name, rows))
        else:
            failed.append(name)
        time.sleep(0.3)  # be gentle with the free server

    # one folder per category, one file per scheme
    for category, code, name, rows in results:
        folder = DATA / category
        folder.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r'[<>:"/\\|?*]+', " ", name).strip()
        path = folder / f"{safe} ({code}).csv"
        write(path, ["Date", "NAV"], rows)
        for old in folder.glob(f"*({code}).csv"):  # the fund was renamed: keep one file per code
            if old.name.lower() != path.name.lower():
                old.unlink()

    print(f"Done. {len(results)} files saved in {DATA}")
    if results:
        newest = [rows[-1][0] for *_, rows in results]
        print(f"Latest NAV date: {max(newest)} in {newest.count(max(newest))} of {len(newest)} files")
    if failed:
        print(f"{len(failed)} failed, their old files are unchanged: {failed}")

    print("Updating TRI benchmarks...", flush=True)
    try:
        download_tri.main()
    except Exception as e:  # IR is still calculated with the TRI already saved
        print(f"TRI update failed: {e}")
        failed.append("TRI benchmarks")

    print("Calculating IR...", flush=True)
    ir_store.main()
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()