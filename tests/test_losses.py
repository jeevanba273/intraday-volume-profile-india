import numpy as np
import pandas as pd
import pytest

from ivp.evaluate import losses as L
from ivp.evaluate import vwap as V

IDX = pd.MultiIndex.from_tuples([("X", pd.Timestamp("2020-01-02")), ("Y", pd.Timestamp("2020-01-02")),
                                 ("X", pd.Timestamp("2020-01-03"))], names=["symbol", "date"])


def _w(rows):
    return pd.DataFrame(rows, index=IDX[:len(rows)], columns=[0, 1])


def test_share_losses_are_in_percentage_points_and_zero_for_a_perfect_forecast():
    a = _w([[0.6, 0.4], [0.5, 0.5]])
    f = _w([[0.5, 0.5], [0.5, 0.5]])
    out = L.share_losses(a, f)
    assert out.loc[IDX[0], "se"] == pytest.approx(100.0)   # (10 pp)^2 in both bins
    assert out.loc[IDX[0], "ae"] == pytest.approx(10.0) and out.loc[IDX[1], ["se", "ae"]].tolist() == [0.0, 0.0]


def test_share_losses_ignore_bins_a_regime_does_not_have():
    a = pd.DataFrame([[0.6, 0.4, np.nan]], index=IDX[:1], columns=[0, 1, 2])
    f = pd.DataFrame([[0.5, 0.5, 0.0]], index=IDX[:1], columns=[0, 1, 2])
    assert L.share_losses(a, f).loc[IDX[0], "se"] == pytest.approx(100.0)


def test_slicing_loss_is_the_multinomial_log_score():
    a, f = _w([[0.6, 0.4]]), _w([[0.5, 0.5]])
    assert L.share_losses(a, f).loc[IDX[0], "slicing"] == pytest.approx(-(0.6 + 0.4) * np.log(0.5))
    assert L.share_losses(a, a).loc[IDX[0], "slicing"] == pytest.approx(-(0.6 * np.log(0.6) + 0.4 * np.log(0.4)))


def test_daily_mean_and_r2_against_a_benchmark():
    s = pd.Series([1.0, 3.0, 4.0], index=IDX)
    assert L.daily_mean(s).tolist() == [2.0, 4.0]
    assert L.r2_vs(pd.Series([2.0, 2.0]), pd.Series([1.0, 1.0])) == pytest.approx(0.5)
    assert L.r2_vs(s, s) == 0.0


def test_tracking_error_is_zero_for_a_perfect_forecast_or_a_flat_price():
    a = _w([[0.6, 0.4]])
    p = _w([[100.0, 110.0]])
    vwap = (a * p).sum(axis=1)
    assert V.tracking_error_bp(a, p, vwap).iloc[0] == pytest.approx(0.0)
    assert V.tracking_error_bp(_w([[0.5, 0.5]]), _w([[100.0, 100.0]]), pd.Series([100.0], index=IDX[:1])).iloc[0] == 0


def test_tracking_error_hand_example_and_empty_bins():
    f, p = _w([[0.5, 0.5]]), _w([[100.0, 110.0]])
    vwap = pd.Series([104.0], index=IDX[:1])               # actual shares 0.6 / 0.4
    assert V.tracking_error_bp(f, p, vwap).iloc[0] == pytest.approx(abs(105.0 - 104.0) / 104.0 * 1e4)
    p_gap = _w([[100.0, np.nan]])                           # nothing traded in bin 1: its weight moves to bin 0
    assert V.tracking_error_bp(f, p_gap, pd.Series([100.0], index=IDX[:1])).iloc[0] == pytest.approx(0.0)
