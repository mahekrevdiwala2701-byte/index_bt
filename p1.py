"""Weekly candles (TradingView style) for Nifty Midcap 100 and Nifty Smallcap 100.

Run:  python p1.py     (same command for the first run and every refresh)

Files created in the "data" folder next to this script:
  nifty_midcap100_weekly.csv   nifty_smallcap100_weekly.csv   latest_close.csv
"""
import csv
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

API_KEY = "364a9fa9bb7699bdf38212"
API_SECRET = "Pcdn801#Kq"

BASE = "https://mtrade.arhamshare.com/apimarketdata"
DATA = Path(__file__).resolve().parent / "data"
START = date(2023, 5, 2)  # 2 May 2023

BASE = "https://mtrade.arhamshare.com/apimarketdata"
DATA = Path(__file__).resolve().parent / "data"
START = date(2023, 5, 2)  # 2 May 2023
# "calendar": one week = Monday to Sunday, using only the days the market traded
# "5days":    one week = every 5 trading days, counted from START
WEEK_BY = "calendar"
# file name -> names the index may have on the server
INDICES = {
    "nifty_midcap100": ["NIFTY MIDCAP 100"],
    "nifty_smallcap100": ["NIFTY SMLCAP 100", "NIFTY SMALLCAP 100"],
}
FIELDS = ["date", "open", "high", "low", "close"]
IST = timezone(timedelta(hours=5, minutes=30))


def call(method, path, token=None, **kwargs):
    headers = {"Authorization": token} if token else {}
    r = requests.request(method, BASE + path, headers=headers, timeout=60, **kwargs)
    try:
        data = r.json()
    except ValueError:
        raise RuntimeError(f"HTTP {r.status_code}: server did not return JSON")
    if data.get("type") != "success":
        errors = (data.get("result") or {}).get("errors", "")
        # field names only, so keys are never printed
        fields = [e.get("field") for e in errors] if isinstance(errors, list) else ""
        raise RuntimeError(f"{data.get('description')} {fields}")
    return data["result"]


def login():
    body = {"appKey": API_KEY, "secretKey": API_SECRET, "source": "WEBAPI"}
    return call("POST", "/auth/login", json=body)["token"]


def clean(name):
    return name.replace(" ", "").upper()


def find_id(token, names):
    result = call("GET", "/instruments/indexlist", token, params={"exchangeSegment": 1})
    ids = {}
    for item in result["indexList"]:  # "NAME_ID"
        name, _, number = item.rpartition("_")
        ids[clean(name)] = int(number)
    for name in names:
        if clean(name) in ids:
            return ids[clean(name)]
    similar = [i for i in result["indexList"] if "CAP" in i.upper()]
    raise RuntimeError(f"{names[0]} not found. Available: {similar}")


def candles(token, instrument_id, start, end, compression):
    params = {"exchangeSegment": "NSECM",
              "exchangeInstrumentID": instrument_id,
              "startTime": start.strftime("%b %d %Y") + " 091500",
              "endTime": end.strftime("%b %d %Y") + " 160000",
              "compressionValue": compression}
    result = call("GET", "/instruments/ohlc", token, params=params)
    time.sleep(1)  # stay under rate limits
    raw = result.get("dataReponse") or ""  # the API's own spelling
    return [c.split("|") for c in raw.split(",") if c.strip()]


def daily_bars(token, instrument_id, start, end):
    """Tries daily candles first, otherwise builds days from hourly candles."""
    error = "no data returned"
    for compression, chunk in (("D", 90), (3600, 30)):
        bars, day = [], start
        try:
            while day <= end:
                last = min(day + timedelta(days=chunk - 1), end)
                bars += candles(token, instrument_id, day, last, compression)
                day = last + timedelta(days=1)
        except RuntimeError as e:
            error = e
            continue
        if bars:
            if compression != "D":
                print("  WARNING: daily candles unavailable, used hourly. "
                      "Closes may differ from TradingView")
            break
    else:
        raise RuntimeError(error)

    days = {}
    for b in sorted(bars, key=lambda b: int(b[0])):
        d = datetime.fromtimestamp(int(b[0]), timezone.utc).date().isoformat()
        o, h, l, c = (float(x) for x in b[1:5])
        if d not in days:
            days[d] = {"date": d, "open": o, "high": h, "low": l, "close": c}
        else:
            x = days[d]
            x.update(high=max(x["high"], h), low=min(x["low"], l), close=c)
    return days


def save(path, fields, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_weekly(path):
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def make_weekly(rows):
    """Monday-Friday weeks, dated by the week's first trading day."""
    weeks = {}
    for d in sorted(rows):
        o, h, l, c = (float(rows[d][k]) for k in ("open", "high", "low", "close"))
        key = date.fromisoformat(d).isocalendar()[:2]  # (year, week number)
        if key not in weeks:
            weeks[key] = {"date": d, "open": o, "high": h, "low": l, "close": c}
        else:
            w = weeks[key]
            w.update(high=max(w["high"], h), low=min(w["low"], l), close=c)
    return list(weeks.values())


def main():
    DATA.mkdir(exist_ok=True)
    token = login()
    print("Login OK")

    now = datetime.now(IST)
    # today counts only after the market has closed
    end = now.date() if now.hour >= 16 else now.date() - timedelta(days=1)

    for filename, names in INDICES.items():
        path = DATA / f"{filename}_weekly.csv"
        old = read_weekly(path)
        # continue from the last saved week; full download only if there is no file
        first = date.fromisoformat(old[-1]["date"]) if old else START

        print(f"Downloading {filename} from {first} ...", flush=True)
        bars = daily_bars(token, find_id(token, names), first, end)
        rows = {d: bar for d, bar in bars.items()
                if first.isoformat() <= d <= end.isoformat()}
        if not rows:
            print("  No data returned, file not changed")
            continue

        kept = [r for r in old if r["date"] < first.isoformat()]
        new = make_weekly(rows)
        save(path, FIELDS, kept + new)
        print(f"  Latest close {new[-1]['close']} on {max(rows)}")

    print(f"Done. Files are in {DATA}")


if __name__ == "__main__":
    main()
