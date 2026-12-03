"""One stock's minute bars as a long table of kept days and bins, and the wide layout every model uses."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ivp import bins as B

REGIME = {"15:30": "main", "15:15": "auction"}


def build_stock(bars: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rows (date, bin) of the kept days with volume, share and bin VWAP, plus day columns: day VWAP, day volume,
    |log change| of the session's last price since the previous kept day, and the regime."""
    b = cfg["bins"]
    t = pd.to_datetime(bars["date"])
    day = t.dt.normalize()
    hm = t.dt.strftime("%H:%M")
    # the closing auction applies only to stocks with derivatives: one still trading after 15:15 keeps the old session
    trades_late = set(day[(hm >= "15:15") & (hm < "15:30")].unique())
    close_of = {d: B.session_close(d, cfg) for d in day.unique()}
    close_of = {d: ("15:30" if c == "15:15" and d in trades_late else c) for d, c in close_of.items()}
    parts = []
    for close in sorted({c for c in close_of.values() if c}):
        sel = day.map(close_of) == close
        f = B.bin_frame(bars[sel], close=close, width=b["width"])
        minutes = B._minutes(close) - B._minutes("09:15")
        keep = B.day_filter(f, minutes, b["min_fraction"], b["max_zero_bins"], b["max_gap"])
        f = f[keep]
        k = minutes // b["width"]
        vol = f[list(range(k))]
        sh = B.shares(vol)
        long = pd.DataFrame({"date": np.repeat(f.index.values, k), "bin": np.tile(np.arange(k), len(f)),
                             "volume": vol.to_numpy().ravel(), "share": sh.to_numpy().ravel(),
                             "vwap": f[[f"vw_{i}" for i in range(k)]].to_numpy().ravel()})
        sess = bars.loc[sel].sort_values("date")
        t = pd.to_datetime(sess["date"])
        sess = sess[(t.dt.strftime("%H:%M") < close).to_numpy()]
        last = sess.groupby(pd.to_datetime(sess["date"]).dt.normalize())["close"].last()
        dayc = pd.DataFrame({"day_vwap": f["day_vwap"], "day_volume": vol.sum(axis=1),
                             "last": last.reindex(f.index), "regime": REGIME[close]})
        parts.append((long, dayc))
    if not parts:
        return pd.DataFrame(columns=["date", "bin", "volume", "share", "vwap", "day_vwap", "day_volume", "abs_ret",
                                     "regime"])
    dayc = pd.concat([d for _, d in parts]).sort_index()
    dayc["abs_ret"] = np.abs(np.log(dayc["last"] / dayc["last"].shift()))
    long = pd.concat([lg for lg, _ in parts], ignore_index=True)
    out = long.join(dayc.drop(columns="last"), on="date")
    return out.sort_values(["date", "bin"]).reset_index(drop=True)


def to_wide(panel: pd.DataFrame, value: str = "share") -> pd.DataFrame:
    """Index (symbol, date), one column per bin; bins a regime does not have are NaN."""
    w = panel.pivot_table(index=["symbol", "date"], columns="bin", values=value, aggfunc="first")
    w.columns = [int(c) for c in w.columns]
    return w.sort_index()


def reconcile(minute_volume: pd.Series, bhav_volume: pd.Series) -> pd.DataFrame:
    """Minute-bar volume of the session against the exchange's total traded quantity, by stock-day."""
    d = pd.concat({"minute": minute_volume, "exchange": bhav_volume}, axis=1).dropna()
    d["ratio"] = d["minute"] / d["exchange"]
    return d
