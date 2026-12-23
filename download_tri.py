"""Daily TRI for Nifty 500, Nifty 100 and Nifty Midcap 100.  Run: python tri.py"""
import csv
import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

DATA = Path(__file__).resolve().parent / "data"
START = date(2005, 4, 1)
SITE = "https://www.niftyindices.com"
INDICES = {  # file name -> index name
    "nifty500_tri.csv": "NIFTY 500",
    "nifty100_tri.csv": "NIFTY 100",
    "midcap100_tri.csv": "NIFTY MIDCAP 100",
    "smallcap100_tri.csv": "NIFTY SMLCAP 100"
}


def fetch(session, name, start, end):
    info = {"name": name, "indexName": name,
            "startDate": start.strftime("%d-%b-%Y"),
            "endDate": end.strftime("%d-%b-%Y")}
    r = requests.post(SITE + "/BackPage/getTotalReturnIndexString",
                      json={"cinfo": str(info)},
                      headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    r.raise_for_status()
    try:
        data = r.json()
        if isinstance(data, dict):  # older reply format
            data = data["d"]
        if isinstance(data, str):
            data = json.loads(data)
        return data
    except (ValueError, KeyError):
        raise RuntimeError(f"No data. Server replied: {r.text.strip()[:200]}")
def main():
    DATA.mkdir(exist_ok=True)
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "X-Requested-With": "XMLHttpRequest",
        "Origin": SITE,
        "Referer": SITE + "/reports/historical-data",
    })
    session.get(SITE, timeout=60)  # sets cookies

    for filename, name in INDICES.items():
        path = DATA / filename
        rows = {}
        if path.exists():
            with path.open(newline="", encoding="utf-8") as f:
                rows = {r["Date"]: r["TRI"] for r in csv.DictReader(f)}

        day = date.fromisoformat(max(rows)) if rows else START
        before = len(rows)
        while day <= date.today():
            last = min(day + timedelta(days=364), date.today())
            for item in fetch(session, name, day, last):
                d = datetime.strptime(item["Date"], "%d %b %Y").date().isoformat()
                rows[d] = item["TotalReturnsIndex"]
            day = last + timedelta(days=1)
            time.sleep(1)

        if not rows:
            print(f"{name}: no data")
            continue
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Date", "TRI"])
            writer.writerows(sorted(rows.items()))
        print(f"{name}: added {len(rows) - before} days, up to {max(rows)}")


if __name__ == "__main__":
    main()