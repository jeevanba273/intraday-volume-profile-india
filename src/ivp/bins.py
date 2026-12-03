"""Fifteen-minute bins of one stock's one-minute bars: volume and VWAP per bin, session checks, and shares."""
from __future__ import annotations

import pandas as pd


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def session_close(day: pd.Timestamp, cfg: dict) -> str | None:
    """End of continuous trading on `day` under the configured regimes; None outside the sample."""
    for r in cfg["regimes"]:
        if pd.Timestamp(r["start"]) <= day.normalize() <= pd.Timestamp(r["end"]):
            return r["close"]
    return None


def bin_columns(f: pd.DataFrame) -> list[int]:
    return [c for c in f.columns if isinstance(c, int)]


def bin_frame(bars: pd.DataFrame, close: str, open_: str = "09:15", width: int = 15) -> pd.DataFrame:
    """One row per day: volume and typical-price VWAP per bin (bars by start minute, from `open_` up to but not
    including `close`), the day's VWAP, the number of bars in the session, bars after `close` (a bar stamped at
    `close` itself is the closing print and is neither binned nor late), and the longest run of minutes without a
    bar inside the session."""
    o, c = _minutes(open_), _minutes(close)
    k = (c - o) // width
    t = pd.to_datetime(bars["date"])
    m = t.dt.hour * 60 + t.dt.minute
    d = pd.DataFrame({"day": t.dt.normalize(), "m": m, "volume": bars["volume"].astype(float),
                      "tp": (bars["high"] + bars["low"] + bars["close"]) / 3.0})
    days = pd.Index(sorted(d["day"].unique()), name="date")
    late = d[d["m"] > c].groupby("day").size().reindex(days, fill_value=0)
    s = d[(d["m"] >= o) & (d["m"] < c)].sort_values(["day", "m"]).copy()
    s["bin"] = (s["m"] - o) // width
    s["pv"] = s["tp"] * s["volume"]
    vol = s.pivot_table(index="day", columns="bin", values="volume", aggfunc="sum").reindex(
        index=days, columns=range(k)).fillna(0.0)
    pv = s.pivot_table(index="day", columns="bin", values="pv", aggfunc="sum").reindex(index=days, columns=range(k))
    vw = (pv / vol.where(vol > 0)).rename(columns=lambda b: f"vw_{b}")
    gaps = s["m"].diff().where(s["day"].eq(s["day"].shift()))
    gaps = gaps.fillna(s["m"] - (o - 1))  # run before the first bar
    last_gap = c - s.groupby("day")["m"].max()  # run after the last bar
    max_gap = pd.concat([(gaps - 1).groupby(s["day"]).max(), last_gap - 1], axis=1).max(axis=1)
    out = vol.copy()
    out.columns = list(range(k))
    out = pd.concat([out, vw], axis=1)
    tot = vol.sum(axis=1)
    out["day_vwap"] = pv.sum(axis=1, min_count=1) / tot.where(tot > 0)
    out["bars"] = s.groupby("day").size().reindex(days, fill_value=0)
    out["late_bars"] = late
    out["max_gap"] = max_gap.reindex(days).fillna(c - o)
    out.index.name = "date"
    return out


def day_filter(f: pd.DataFrame, minutes: int, min_fraction: float = 0.8, max_zero_bins: int = 5,
               max_gap: int = 30) -> pd.Series:
    """Days to keep: enough minutes with trades, few empty bins, no bars after the close, no long halt."""
    vol = f[bin_columns(f)]
    weekday = pd.Series(pd.DatetimeIndex(f.index).dayofweek < 5, index=f.index)  # weekend special sessions out
    return ((f["bars"] >= min_fraction * minutes) & ((vol == 0).sum(axis=1) <= max_zero_bins)
            & (f["late_bars"] == 0) & (f["max_gap"] <= max_gap) & weekday)


def shares(vol: pd.DataFrame) -> pd.DataFrame:
    return vol.div(vol.sum(axis=1), axis=0)
