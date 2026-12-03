"""Trading calendar and expiry days, 2016 to the latest day: expiry dates read from the NSE F&O bhavcopies (2016-2025
from the companion study's download, 2026 fetched here from the NSE archive), the 2026 cash bhavcopies (total traded
quantity per stock, to measure the closing auction's share of the day's volume), and the calendar flags.
Outputs: data/derived/calendar.parquet, data/derived/expiry_rows.parquet, data/derived/bhav_volume_2026.parquet."""
from __future__ import annotations

import datetime as dt
import json
import re
import time
from pathlib import Path

import pandas as pd
import requests

from ivp import config as C
from ivp.data import calendar as K
from ivp.data import minute as M
from ivp.data import nse

RAW = C.ROOT / "data" / "raw" / "nse"
OUT = C.ROOT / "data" / "derived"
LEGACY = re.compile(r"fo(\d{2})([A-Z]{3})(\d{4})bhav", re.I)
UDIFF = re.compile(r"_(\d{8})_F_")


def name_date(name: str) -> dt.date | None:
    if m := UDIFF.search(name):
        return dt.datetime.strptime(m.group(1), "%Y%m%d").date()
    if m := LEGACY.search(name):
        return dt.datetime.strptime("".join(m.groups()).title(), "%d%b%Y").date()
    return None


def fetch_2026(kind: str, url, today: dt.date) -> list[Path]:
    """Download the 2026 bhavcopies of one kind (skip existing files; a 404 means no session that day)."""
    folder = RAW / kind / "2026"
    folder.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    s.headers.update(nse.HEADERS)
    got = []
    d = dt.date(2026, 1, 1)
    while d <= today:
        path = folder / f"{d:%Y%m%d}.csv.zip"
        if d.weekday() < 5 and not path.exists() and not (folder / f"{d:%Y%m%d}.closed").exists():
            for attempt in range(4):
                try:
                    r = s.get(url(d), timeout=30)
                except requests.RequestException:
                    time.sleep(2 * (attempt + 1))
                    continue
                if r.status_code == 200 and nse.file_date(r.content) == d:
                    path.write_bytes(r.content)
                elif r.status_code == 404 and nse.missing_means_closed(d, today):
                    (folder / f"{d:%Y%m%d}.closed").touch()
                break
            time.sleep(0.5)
        if path.exists():
            got.append(path)
        d += dt.timedelta(days=1)
    return got


def main() -> None:
    cfg = C.load_config()
    today = dt.date.today()
    cache = OUT / "expiry_rows_2015_2025.parquet"  # the companion study's files do not change
    if cache.exists():
        old_rows = pd.read_parquet(cache)
    else:
        old = sorted(C.resolve(cfg["paths"]["p02_fo_dir"]).glob("20[12][0-9]/*.zip"))
        old = [p for p in old if (d := name_date(p.name)) and dt.date(2015, 12, 1) <= d <= dt.date(2025, 12, 31)]
        old_rows = pd.concat([nse.parse_expiries(p.read_bytes()) for p in old], ignore_index=True).drop_duplicates()
        old_rows.to_parquet(cache)
    new = fetch_2026("fo", nse.fo_url, today)
    exp_rows = pd.concat([old_rows] + [nse.parse_expiries(p.read_bytes()) for p in new],
                         ignore_index=True).drop_duplicates()
    exp_rows.to_parquet(OUT / "expiry_rows.parquet")
    e = K.expiries(exp_rows)
    # trading days: the regular sessions of two reference stocks (special evening and weekend sessions left out)
    dirs = [C.resolve(p) for p in C.minute_dirs(cfg)]
    days = K.regular_sessions(pd.concat([M.load_minutes(s, dirs) for s in ("RELIANCE", "INFY")]))
    days = days[(days >= "2015-12-01") & (days <= pd.Timestamp(today))]
    cal = K.calendar_flags(days, e["monthly"], e["index_weekly"])
    cal.to_parquet(OUT / "calendar.parquet")
    cash = fetch_2026("cm", nse.cm_url, today)
    pd.concat([nse.parse_cash_volume(p.read_bytes()) for p in cash], ignore_index=True).to_parquet(
        OUT / "bhav_volume_2026.parquet")
    m = e["monthly"]
    weekday = pd.Series(m.day_name(), index=m.year).groupby(level=0).agg(lambda s: s.value_counts().to_dict())
    first_tue = min((x for x in m if x.weekday() == 1 and x.year >= 2025), default=None)
    print(json.dumps({"days": len(cal), "first": str(cal.index.min().date()), "last": str(cal.index.max().date()),
                      "monthly_expiries": len(m), "first_tuesday_monthly_expiry_2025+": str(first_tue),
                      "expiry_weekdays_by_year": {int(k): v for k, v in weekday.items()},
                      "index_weekly_expiries": len(e["index_weekly"]), "fo_2026_files": len(new),
                      "cm_2026_files": len(cash)}, indent=1, default=str))


if __name__ == "__main__":
    main()
