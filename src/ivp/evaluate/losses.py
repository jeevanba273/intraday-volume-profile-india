"""Losses of volume-share forecasts per stock-day (frames indexed by symbol and date, one column per bin)."""
from __future__ import annotations

import numpy as np
import pandas as pd

FLOOR = 1e-6  # forecast shares below this are floored in the log score


def share_losses(actual: pd.DataFrame, fc: pd.DataFrame) -> pd.DataFrame:
    """Per stock-day, over the bins the actual day has: mean squared error (squared percentage points), mean absolute
    error (percentage points), and the slicing loss of Brownlees, Cipollini and Gallo (2011, eq. 30 of the working
    paper): minus the sum over bins of actual share times log forecast share."""
    a, f = actual.align(fc, join="inner")
    have = a.notna()
    e = (a - f.where(have)) * 100.0
    n = have.sum(axis=1)
    slicing = -(a * np.log(f.clip(lower=FLOOR))).where(have).sum(axis=1)
    return pd.DataFrame({"se": (e ** 2).sum(axis=1) / n, "ae": e.abs().sum(axis=1) / n, "slicing": slicing})


def daily_mean(loss: pd.Series) -> pd.Series:
    """Average across stocks of a per stock-day loss, by date."""
    return loss.groupby(level="date").mean()


def r2_vs(bench: pd.Series, model: pd.Series) -> float:
    """1 - model loss / benchmark loss, over the rows both have."""
    b, m = bench.align(model, join="inner")
    return float(1.0 - m.sum() / b.sum())
