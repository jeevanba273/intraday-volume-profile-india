"""Rolling-mean benchmarks: each bin's share averaged over a stock's previous kept days (the practitioners'
static VWAP curve), and a calendar version with a separate curve for expiry days."""
from __future__ import annotations

import pandas as pd


def _normalise(f: pd.DataFrame) -> pd.DataFrame:
    return f.div(f.sum(axis=1, min_count=1), axis=0)


def _past_mean(sh: pd.DataFrame, window: int) -> pd.DataFrame:
    """Mean of the previous `window` rows of each stock (rows must be in date order within a stock)."""
    return sh.groupby(level="symbol", group_keys=False).apply(
        lambda g: g.shift(1).rolling(window, min_periods=window).mean())


def rolling_mean(sh: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Forecast for day t: the mean share of each bin over the stock's previous `window` days, renormalised."""
    return _normalise(_past_mean(sh.sort_index(), window))


def ewma_mean(sh: pd.DataFrame, halflife: float, min_periods: int = 20) -> pd.DataFrame:
    """Forecast for day t: an exponentially weighted mean of each bin's share over the stock's previous days
    (weight halves every `halflife` days), renormalised."""
    sh = sh.sort_index()
    past = sh.groupby(level="symbol", group_keys=False).apply(
        lambda g: g.shift(1).ewm(halflife=halflife, min_periods=min_periods).mean())
    return _normalise(past)


def pooled_mean(sh: pd.DataFrame, window: int, weight: float) -> pd.DataFrame:
    """A pooled profile without learning: `weight` times the stock's rolling mean plus (1 - `weight`) times the
    average of all stocks' rolling means on the same day, renormalised."""
    own = rolling_mean(sh, window)
    market = own.groupby(level="date").transform("mean")
    return _normalise(weight * own + (1.0 - weight) * market)


def best_of(sh: pd.DataFrame, fcs: dict, start, end) -> tuple[object, dict]:
    """The forecast with the smallest mean squared error of the shares on the days in [start, end], all scored on
    the stock-days every forecast covers; returns (its key, mean squared error of each)."""
    d = sh.index.get_level_values("date")
    rows = (d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))
    fcs = {k: f.reindex(sh.index) for k, f in fcs.items()}
    for f in fcs.values():
        rows &= f.notna().any(axis=1).to_numpy()
    a = sh[rows]
    mse = {k: float(((f[rows] - a) ** 2).stack().mean()) for k, f in fcs.items()}
    return min(mse, key=mse.get), mse


def best_window(sh: pd.DataFrame, windows: list[int], start, end) -> tuple[int, dict[int, float]]:
    """The window whose rolling mean has the smallest mean squared error of the shares on the days in [start, end]
    (all windows scored on the same stock-days)."""
    return best_of(sh, {w: rolling_mean(sh, w) for w in windows}, start, end)


def rolling_mean_realtime(sh: pd.DataFrame, windows: list[int], test_years: list[int],
                          lookback_years: int = 2) -> tuple[pd.DataFrame, dict[int, int]]:
    """A rolling mean whose window is chosen again before each test year: the window of `windows` with the smallest
    squared error over the `lookback_years` calendar years before it, using only those years. Returns the forecasts
    for the days of the test years and the window chosen for each year."""
    d = sh.index.get_level_values("date")
    fcs = {w: rolling_mean(sh, w) for w in windows}
    parts, chosen = [], {}
    for y in test_years:
        w, _ = best_of(sh, fcs, f"{y - lookback_years}-01-01", f"{y - 1}-12-31")
        chosen[y] = int(w)
        parts.append(fcs[w][d.year == y])
    return pd.concat(parts).sort_index(), chosen


def rolling_mean_calendar(sh: pd.DataFrame, expiry: pd.Series, window: int = 20,
                          expiry_window: int = 6) -> pd.DataFrame:
    """As `rolling_mean`, but an expiry day's forecast averages the stock's previous `expiry_window` expiry days and
    any other day's averages its previous `window` non-expiry days."""
    sh = sh.sort_index()
    is_exp = expiry.reindex(sh.index.get_level_values("date")).fillna(False).to_numpy(dtype=bool)
    out = pd.concat([_past_mean(sh[is_exp], expiry_window), _past_mean(sh[~is_exp], window)])
    return _normalise(out.reindex(sh.index))
