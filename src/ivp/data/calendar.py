"""Trading-calendar flags known before each day: derivatives expiry days, month-ends and holidays."""
from __future__ import annotations

import numpy as np
import pandas as pd

INDEX_OPTIONS = ("NIFTY", "BANKNIFTY")


def expiries(rows: pd.DataFrame) -> dict[str, pd.DatetimeIndex]:
    """From parsed F&O expiry rows: the monthly stock-derivatives expiry (the earliest stock-futures expiry of each
    month) and the weekly expiry days of the NIFTY and BANKNIFTY index options."""
    fut = rows.loc[rows["kind"] == "stock_future", "expiry"].drop_duplicates()
    monthly = fut.groupby(fut.dt.to_period("M")).min().sort_values()
    idx = rows.loc[(rows["kind"] == "index_option") & rows["symbol"].isin(INDEX_OPTIONS), "expiry"]
    return {"monthly": pd.DatetimeIndex(monthly.to_numpy()),
            "index_weekly": pd.DatetimeIndex(sorted(idx.drop_duplicates()))}


def regular_sessions(bars: pd.DataFrame, min_bars: int = 200) -> pd.DatetimeIndex:
    """Weekdays on which a reference stock traded in at least `min_bars` minutes of the regular session (09:15 to
    15:30): special evening sessions (Muhurat) and weekend sessions are left out."""
    t = pd.to_datetime(bars["date"])
    hm = t.dt.strftime("%H:%M")
    regular = (hm >= "09:15") & (hm < "15:30") & (t.dt.dayofweek < 5)
    n = t[regular].dt.normalize().value_counts()
    return pd.DatetimeIndex(sorted(n.index[n >= min_bars]))


def calendar_flags(days: pd.DatetimeIndex, monthly: pd.DatetimeIndex, weekly: pd.DatetimeIndex) -> pd.DataFrame:
    """Flags for each trading day in `days`; a holiday is a weekday without a session between two trading days."""
    days = pd.DatetimeIndex(sorted(days))
    f = pd.DataFrame(index=days)
    f["weekday"] = days.weekday
    f["expiry"] = days.isin(monthly)
    f["pre_expiry"] = np.r_[f["expiry"].to_numpy()[1:], False]
    f["index_expiry"] = days.isin(weekly)
    per = days.to_period("M")
    last_is_month_end = (days[-1] + pd.offsets.BDay(1)).month != days[-1].month if len(days) else False
    f["month_end"] = np.r_[per[1:] != per[:-1], last_is_month_end]
    gap = np.busday_count(days[:-1].values.astype("datetime64[D]"), days[1:].values.astype("datetime64[D]"))
    after_gap = gap > 1  # a weekday with no session between day i and day i+1
    f["pre_holiday"] = np.r_[after_gap, False]
    f["post_holiday"] = np.r_[False, after_gap]
    f.index.name = "date"
    return f
