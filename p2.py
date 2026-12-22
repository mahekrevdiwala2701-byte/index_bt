"""NAV history of Regular Growth Large, Mid and Small Cap funds."""
import csv
import re
import time
from datetime import datetime
from pathlib import Path

import requests

LIST_URL = "https://portal.amfiindia.com/spages/NAVAll.txt"  # today's scheme list
HISTORY_URL = "https://api.mfapi.in/mf/{}"                   # full NAV history
DATA = Path(__file__).resolve().parent / "data_regular"
CATEGORIES = {"Equity Scheme - Large Cap Fund": "Large Cap",
              "Equity Scheme - Mid Cap Fund": "Mid Cap",
              "Equity Scheme - Small Cap Fund": "Small Cap"}
SKIP_WORDS = ("direct", "idcw", "dividend", "bonus",
              "income distribution", "payout", "reinvest")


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


def find_schemes():
    """Regular + Growth schemes under the three category headings."""
    lines = get(LIST_URL).content.decode("utf-8-sig", errors="replace").splitlines()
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
    schemes = find_schemes()
    if not schemes:
        raise RuntimeError("No schemes found, files not changed")
    print(f"{len(schemes)} schemes found", flush=True)

    results, failed = [], []
    for n, (category, code, name) in enumerate(schemes, 1):
        print(f"{n}/{len(schemes)} {name}", flush=True)
        try:
            data = get(HISTORY_URL.format(code)).json()["data"]
            rows = sorted(
                [datetime.strptime(d["date"], "%d-%m-%Y").date().isoformat(), d["nav"]]
                for d in data)
        except (requests.RequestException, ValueError, KeyError) as e:
            rows = []
            print(f"  failed: {e}")
        if rows:
            results.append((category, code, name, rows))
        else:
            failed.append(name)
        time.sleep(0.3)  # be gentle with the free server

    # one folder per category, one file per scheme
    for category, code, name, rows in results:
        folder = DATA / category
        folder.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r'[<>:"/\\|?*]+', " ", name).strip()
        write(folder / f"{safe} ({code}).csv", ["Date", "NAV"], rows)

    print(f"Done. {len(results)} files saved in {DATA}")
    if failed:
        print(f"{len(failed)} failed, their old files are unchanged: {failed}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()