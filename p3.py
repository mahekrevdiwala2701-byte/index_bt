"""Daily candles for Nifty Midcap 100 and Nifty Smallcap 100.

Run:  python p3.py     (p1.py and keys.py must be in the same folder)
"""
from datetime import datetime

import p1

# index in p1.py -> daily file name in the data folder
FILES = {
    "nifty_midcap100": "midcap_everyday.csv",
    "nifty_smallcap100": "smallcap_everyday.csv",
}


def main():
    p1.DATA.mkdir(exist_ok=True)
    token = p1.login()
    print("Login OK")

    now = datetime.now(p1.IST)
    # today counts only after the market has closed
    end = now.date() if now.hour >= 16 else now.date() - p1.timedelta(days=1)

    for key, filename in FILES.items():
        path = p1.DATA / filename
        old = p1.read_weekly(path)  # reads daily CSVs too
        first = old[-1]["date"] if old else p1.START

        print(f"Downloading {filename} from {first} to {end} ...", flush=True)
        bars = p1.daily_bars(token, p1.find_id(token, p1.INDICES[key]), first, end)
        days = {d: bar for d, bar in bars.items() if first <= d <= end}
        if not days:
            print("  No data returned, file not changed")
            continue

        # old days stay, new days are added at the bottom
        rows = [r for r in old if r["date"] < first] + [days[d] for d in sorted(days)]
        p1.save(path, rows)
        print(f"  Added {len(rows) - len(old)} days. Data up to {max(days)}")


if __name__ == "__main__":
    main()