"""Daily job: download the NAV history of Regular Growth Large, Mid and Small Cap funds,
then calculate their information ratio (IR).

Run by itself every day:  python p2.py --setup     (type this once, on Windows)
Run now, by hand:         python p2.py

The daily run also updates the index prices (p1.py) and sends the new data to GitHub, so the online app gets it.
What the last daily run did is in p2.log.

NAVs -> data_regular/<Category>/<scheme> (<code>).csv
IR   -> data_ir/<Category>/<scheme> (<code>).csv  and  data_ir/ir_summary.csv
"""
import csv
import os
import re
import subprocess
import sys
import time
import traceback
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


# ---------------------------------------------------------------- daily run

ROOT = Path(__file__).resolve().parent
TASK = "Index_bt daily update"
# Funds publish the NAV of a day until 11 PM. The morning run picks up anything that came late.
TIMES = ("23:30", "09:30")
FOLDERS = ("data", "data_ir", "data_regular")  # only these are sent to GitHub, never code


def git(*args):
    """Run one git command. True if it worked."""
    try:
        r = subprocess.run(["git", *args], cwd=ROOT, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           encoding="utf-8", errors="replace", timeout=600,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"  git {args[0]}: {e}")
        return False
    if r.returncode and r.stdout.strip():
        print(f"  git {args[0]}: {r.stdout.strip()[-600:]}")
    return r.returncode == 0


def send_to_github():
    if not git("add", "--", *FOLDERS):
        return False
    if git("diff", "--cached", "--quiet", "--", *FOLDERS):
        print("  no new data")
    elif not git("commit", "-q", "-m", f"Daily data {datetime.now():%Y-%m-%d %H:%M}", "--", *FOLDERS):
        return False
    if git("push", "-q"):  # also sends what an earlier run could not send, e.g. without internet
        return True
    print("  getting the newer commits from GitHub first")
    git("reset", "-q")  # only un-stages; every edited file stays as it is
    if git("pull", "-q", "--no-rebase", "--no-edit"):
        return git("push", "-q")
    git("merge", "--abort")
    return False


def index_prices():
    import p1  # here, so that python p2.py works without keys.py
    p1.main()


def daily():
    """Everything of one day. One step failing does not stop the next one."""
    print(f"===== {datetime.now():%d-%m-%Y %H:%M} =====", flush=True)
    problems = []
    for name, step in (("index prices (p1.py)", index_prices), ("NAV / TRI / IR", main)):
        try:
            step()
        except SystemExit as e:  # raised at the end when a part of the step failed
            if e.code:
                problems.append(name)
        except Exception:
            traceback.print_exc(file=sys.stdout)
            problems.append(name)
    print("Sending the data to GitHub...", flush=True)
    if not send_to_github():
        problems.append("GitHub")
    print("PROBLEM in: " + ", ".join(problems) if problems else "ALL OK", flush=True)
    return 1 if problems else 0


def setup():
    """Add the daily run to Windows Task Scheduler, or replace it. True if it worked."""
    def q(text):
        return "'" + str(text).replace("'", "''") + "'"
    python = Path(sys.executable).with_name("pythonw.exe")  # runs without a window
    if not python.exists():
        python = Path(sys.executable)
    argument = f'"{Path(__file__).resolve()}" --daily'
    triggers = ", ".join(f"(New-ScheduledTaskTrigger -Daily -At {q(t)})" for t in TIMES)
    script = (
        "$ErrorActionPreference = 'Stop'; "
        f"$a = New-ScheduledTaskAction -Execute {q(python)} -Argument {q(argument)} -WorkingDirectory {q(ROOT)}; "
        "$s = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -AllowStartIfOnBatteries "
        "-DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 4); "
        f"Register-ScheduledTask -TaskName {q(TASK)} -Action $a -Trigger @({triggers}) -Settings $s -Force | Out-Null")
    if subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script]).returncode:
        print("The daily run could NOT be added. Send a picture of this window.")
        return False
    print(f"Done. p2.py now runs by itself every day at {' and '.join(TIMES)}. Running it once now...", flush=True)
    return True


if __name__ == "__main__":
    if "--setup" in sys.argv:
        raise SystemExit(daily() if setup() else 1)
    if "--daily" in sys.argv:  # started by Windows: there is no window, so everything goes to p2.log
        with (ROOT / "p2.log").open("w", encoding="utf-8") as sys.stdout:
            sys.stderr = sys.stdout
            code = daily()
        raise SystemExit(code)