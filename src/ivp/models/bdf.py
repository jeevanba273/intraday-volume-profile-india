"""The component model of Bialkowski, Darolles and Le Fol (2008): each stock's intraday volume series is split by
principal components across stocks into a common part and a stock-specific part. On each day both are estimated on
the previous `window` trading days only; the common part is forecast by its average at the same bin over the
window and the specific part by an AR(1) iterated through the day from the last bin of the previous day."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ivp.models import rolling as R


def _cube(sh: pd.DataFrame) -> tuple[np.ndarray, list, list]:
    """Array [date, stock, bin] with NaN where a stock-day or bin is missing."""
    dates = sorted(sh.index.get_level_values("date").unique())
    stocks = sorted(sh.index.get_level_values("symbol").unique())
    full = sh.reindex(pd.MultiIndex.from_product([stocks, dates], names=["symbol", "date"]))
    a = full.to_numpy(dtype=float).reshape(len(stocks), len(dates), sh.shape[1]).transpose(1, 0, 2)
    return a, dates, stocks


def _ar1_paths(e: np.ndarray, steps: int) -> np.ndarray:
    """Per column of e (time x stocks): fit e_s = c + phi e_{s-1} by least squares and iterate `steps` ahead."""
    x, y = e[:-1], e[1:]
    mx, my = x.mean(axis=0), y.mean(axis=0)
    vx = ((x - mx) ** 2).mean(axis=0)
    phi = np.where(vx > 1e-18, ((x - mx) * (y - my)).mean(axis=0) / np.where(vx > 1e-18, vx, 1.0), 0.0)
    c = my - phi * mx
    out, prev = np.empty((steps, e.shape[1])), e[-1]
    for k in range(steps):
        prev = c + phi * prev
        out[k] = prev
    return out


def bdf_forecast(sh: pd.DataFrame, window: int = 20, n_factors: int = 1, min_present: float = 1.0) -> pd.DataFrame:
    """Day-ahead share forecasts, index (symbol, date) x bins like `sh`. A stock enters the day's decomposition if it
    has at least `min_present` of the `window` earlier trading days, its missing days filled with its mean over the
    present ones; other stocks get their rolling mean. Bins missing on any window day (a shorter session) are left
    out (NaN)."""
    sh = sh.sort_index()
    a, dates, stocks = _cube(sh)
    present = ~np.isnan(a).all(axis=2)
    out = np.full_like(a, np.nan)
    need = int(np.ceil(min_present * window - 1e-9))
    for i in range(window, len(dates)):
        block = a[i - window:i]
        here = present[i - window:i]
        ok = present[i] & (here.sum(axis=0) >= need)
        if ok.sum() <= n_factors:
            continue
        b = block[:, ok].copy()
        gaps = ~here[:, ok]
        if gaps.any():
            means = np.nanmean(np.where(gaps[:, :, None], np.nan, b), axis=0)
            b[gaps] = np.broadcast_to(means, b.shape)[gaps]
        bins = np.where(~np.isnan(b).any(axis=(0, 1)))[0]
        if len(bins) == 0:
            continue
        x = b[:, :, bins].transpose(0, 2, 1).reshape(window * len(bins), ok.sum())
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        common = (u[:, :n_factors] * s[:n_factors]) @ vt[:n_factors]
        common_fc = common.reshape(window, len(bins), -1).mean(axis=0)
        fc = np.clip(common_fc + _ar1_paths(x - common, len(bins)), 0.0, None)
        fc = fc / fc.sum(axis=0, keepdims=True)
        rows = out[i]
        idx = np.where(ok)[0]
        rows[np.ix_(idx, bins)] = fc.T
    f = pd.DataFrame(out.transpose(1, 0, 2).reshape(-1, a.shape[2]), columns=sh.columns,
                     index=pd.MultiIndex.from_product([stocks, dates], names=["symbol", "date"])).reindex(sh.index)
    done = f.notna().any(axis=1)
    rm = R.rolling_mean(sh, window)
    return f.where(done, rm, axis=0)


def choose_factors(x: np.ndarray, max_factors: int = 5) -> int:
    """Number of factors minimising the IC_p2 criterion of Bai and Ng (2002) for a (time x stocks) matrix."""
    t, n = x.shape
    s = np.linalg.svd(x, compute_uv=False)
    total = (s ** 2).sum()
    penalty = (n + t) / (n * t) * np.log(min(n, t))
    ic = [np.log((total - (s[:r] ** 2).sum()) / (n * t)) + r * penalty for r in range(1, max_factors + 1)]
    return int(np.argmin(ic)) + 1
