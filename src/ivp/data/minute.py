"""One-minute bars of one stock from several folders of parquet files (one file per symbol)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

COLUMNS = ["date", "high", "low", "close", "volume"]
TZ = "Asia/Kolkata"


def _wall_clock(s: pd.Series) -> pd.Series:
    """Indian wall-clock time without a time zone; naive times are taken to be Indian time already."""
    s = pd.to_datetime(s)
    if s.dt.tz is not None:
        s = s.dt.tz_convert(TZ).dt.tz_localize(None)
    return s


def symbol_of(stem: str) -> str:
    """NSE symbol of a file name: some downloads write the ampersand of symbols such as M&M as an underscore
    (NSE symbols contain no underscores)."""
    return stem.replace("_", "&")


def _stems(symbol: str) -> list[str]:
    return list(dict.fromkeys([symbol.replace("&", "_"), symbol]))


def load_minutes(symbol: str, dirs: list[Path]) -> pd.DataFrame:
    """All bars of `symbol` found in `dirs`, as naive Indian wall-clock times, sorted, one row per minute; where a
    minute appears in several folders (or files) the later one's bar is kept."""
    frames = []
    k = 0
    for d in dirs:
        for stem in _stems(symbol):
            path = Path(d) / f"{stem}.parquet"
            if path.exists():
                f = pd.read_parquet(path, columns=COLUMNS)
                frames.append(f.assign(date=_wall_clock(f["date"]), _src=k))
                k += 1
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    d = pd.concat(frames, ignore_index=True).sort_values(["date", "_src"])
    d = d.drop_duplicates("date", keep="last")
    return d[COLUMNS].reset_index(drop=True)
