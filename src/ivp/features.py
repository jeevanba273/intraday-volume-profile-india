"""Features for day-ahead share forecasts, one row per stock, day and bin, built only from information available
at the close of the previous kept day (lags count the stock's kept days) and from the calendar of the day itself."""
from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = (1, 2, 5, 10, 20)
WEEKDAYS = [f"wd{i}" for i in range(5)]  # Monday to Friday as dummies
FLAGS = ["expiry", "pre_expiry", "index_expiry", "month_end", "pre_holiday", "post_holiday"]
CAL = WEEKDAYS + FLAGS
GROUPS = {"own": [f"lag{k}" for k in LAGS] + ["mean20"], "market": ["mkt_lag1", "mkt_mean20"],
          "volume": ["rel_logvol1", "abs_ret1"], "calendar": CAL, "stock": ["stock"]}
FEATURES = GROUPS["own"] + GROUPS["market"] + GROUPS["volume"] + CAL + ["bin", "stock"]


def without(*groups: str) -> list[str]:
    """FEATURES without the columns of the named groups (the bin always stays)."""
    drop = {c for g in groups for c in GROUPS[g]}
    return [c for c in FEATURES if c not in drop]


def calendar_inputs(cal: pd.DataFrame) -> pd.DataFrame:
    """The day's calendar inputs (index date): weekday dummies and the 0/1 flags."""
    out = pd.DataFrame({f"wd{i}": (cal["weekday"] == i).astype(int) for i in range(5)}, index=cal.index)
    return out.join(cal[FLAGS].astype(int))


def day_inputs(panel: pd.DataFrame) -> pd.DataFrame:
    """Per stock and kept day (index symbol, date): the log volume of the previous kept day relative to its mean
    over the 20 kept days before, and the absolute return of the previous kept day."""
    day = panel.groupby(["symbol", "date"])[["day_volume", "abs_ret"]].first().sort_index()
    lv1 = np.log(day["day_volume"]).groupby(level="symbol").shift(1)
    day["rel_logvol1"] = lv1 - lv1.groupby(level="symbol").transform(lambda x: x.rolling(20, min_periods=20).mean())
    day["abs_ret1"] = day["abs_ret"].groupby(level="symbol").shift(1)
    return day[["rel_logvol1", "abs_ret1"]]


def _long(w: pd.DataFrame, name: str) -> pd.Series:
    s = w.stack(future_stack=True)
    s.index = s.index.set_names(["symbol", "date", "bin"])
    return s.rename(name)


def make_features(panel: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Columns symbol, date, bin, the features in FEATURES (bin included) and the target share."""
    p = panel.sort_values(["symbol", "date", "bin"])
    w = p.set_index(["symbol", "date", "bin"])["share"].unstack("bin")  # kept days only: lags count kept days
    g = w.groupby(level="symbol", group_keys=False)
    cols = [_long(g.shift(k), f"lag{k}") for k in LAGS]
    cols.append(_long(g.apply(lambda x: x.shift(1).rolling(20, min_periods=20).mean()), "mean20"))
    f = pd.concat(cols, axis=1)
    mkt = f[["lag1", "mean20"]].groupby(level=["date", "bin"]).transform("mean")
    f["mkt_lag1"], f["mkt_mean20"] = mkt["lag1"], mkt["mean20"]
    out = p[["symbol", "date", "bin", "share"]].join(f, on=["symbol", "date", "bin"])
    out = out.join(day_inputs(p), on=["symbol", "date"])
    out = out.join(calendar_inputs(cal), on="date")
    codes = {s: i for i, s in enumerate(sorted(p["symbol"].unique()))}
    out["stock"] = out["symbol"].map(codes).astype(int)
    return out[["symbol", "date", "bin"] + [c for c in FEATURES if c != "bin"] + ["share"]].reset_index(drop=True)
