"""Forecast comparison tests (as tested in the companion momentum study): Diebold-Mariano with Newey-West
variance and the Harvey-Leybourne-Newbold correction, and the model confidence set of Hansen, Lunde and Nason
(2011) with a stationary block bootstrap."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from arch.bootstrap import MCS
from scipy import stats


def nw_lags(T: int, h: int = 1) -> int:
    return max(h - 1, int(np.floor(4 * (T / 100) ** (2 / 9))))


def _nw_lrv(x: np.ndarray, lags: int) -> float:
    x = x - x.mean()
    n = len(x)
    lrv = x @ x / n
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (x[k:] @ x[:-k]) / n
    return float(lrv)


def dm_test(d, h: int = 1, hln: bool = True) -> tuple[float, float]:
    """DM test on the loss differential d = loss_A - loss_B; a negative statistic means A is better. Two-sided p
    from t(T-1)."""
    d = np.asarray(d, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 3 or np.all(d == 0.0):
        return 0.0, 1.0
    lrv = _nw_lrv(d, nw_lags(n, h))
    if lrv <= 1e-300:
        return math.copysign(math.inf, d.mean()), 0.0
    s = d.mean() / math.sqrt(lrv / n)
    if hln:
        s *= math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(s), float(2 * stats.t.sf(abs(s), df=n - 1))


def block_bootstrap(daily: pd.DataFrame, stat, block: int = 20, reps: int = 2000, seed: int = 0) -> np.ndarray:
    """Moving-block bootstrap over dates: `reps` draws of `stat` applied to rows (dates, in order) resampled in
    blocks of `block` consecutive dates, keeping the cross-section of each date together."""
    rng = np.random.default_rng(seed)
    n = len(daily)
    k = math.ceil(n / block)
    out = np.empty(reps)
    for r in range(reps):
        starts = rng.integers(0, n - block + 1, size=k)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        out[r] = stat(daily.iloc[idx])
    return out


def interval(draws: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of bootstrap draws."""
    a = (1 - level) / 2
    return float(np.quantile(draws, a)), float(np.quantile(draws, 1 - a))


def mcs_losses(L: pd.DataFrame, alpha: float = 0.10, reps: int = 10000, seed: int = 0) -> list[str]:
    """Models in the model confidence set at level `alpha` (range statistic, block length T^(1/3))."""
    L = L.dropna()
    m = MCS(L, size=alpha, reps=reps, block_size=math.ceil(len(L) ** (1 / 3)), method="R", seed=seed)
    m.compute()
    return [str(c) for c in m.included]
