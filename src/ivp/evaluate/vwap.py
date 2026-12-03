"""VWAP replication error of a static schedule: trade the forecast share of the order in each bin at that bin's VWAP
(Brownlees, Cipollini and Gallo 2011, section 4), against the day's VWAP."""
from __future__ import annotations

import pandas as pd


def tracking_error_signed_bp(fc: pd.DataFrame, bin_vwap: pd.DataFrame, day_vwap: pd.Series) -> pd.Series:
    """(sum_k f_k p_k / sum_k f_k - VWAP) / VWAP in basis points per stock-day, over the bins with a price (the
    weight of a bin where nothing traded is spread over the others in proportion): the extra cost of a buy order
    over the day's VWAP (a sell order's is its negative)."""
    f, p = fc.align(bin_vwap, join="inner")
    w = f.where(p.notna())
    price = (w * p).sum(axis=1) / w.sum(axis=1)
    v = day_vwap.reindex(price.index)
    return ((price - v) / v * 1e4).rename("te_signed_bp")


def tracking_error_bp(fc: pd.DataFrame, bin_vwap: pd.DataFrame, day_vwap: pd.Series) -> pd.Series:
    """|sum_k f_k p_k / sum_k f_k - VWAP| / VWAP in basis points per stock-day (see tracking_error_signed_bp)."""
    return tracking_error_signed_bp(fc, bin_vwap, day_vwap).abs().rename("te_bp")
