import numpy as np
import pandas as pd
import pytest

from ivp.models import rolling as R

DAYS = pd.bdate_range("2020-01-01", periods=6)


def _sh(rows, symbol="X"):
    idx = pd.MultiIndex.from_product([[symbol], DAYS[:len(rows)]], names=["symbol", "date"])
    return pd.DataFrame(rows, index=idx, columns=[0, 1])


def test_rolling_mean_hand_example_and_rows_sum_to_one():
    sh = _sh([[0.2, 0.8], [0.4, 0.6], [0.6, 0.4], [0.5, 0.5]])
    f = R.rolling_mean(sh, window=2)
    assert f.iloc[:2].isna().all().all()
    assert f.iloc[2].tolist() == pytest.approx([0.3, 0.7]) and f.iloc[3].tolist() == pytest.approx([0.5, 0.5])
    assert f.dropna().sum(axis=1).tolist() == pytest.approx([1.0, 1.0])


def test_rolling_mean_has_no_look_ahead():
    sh = _sh([[0.2, 0.8], [0.4, 0.6], [0.6, 0.4], [0.5, 0.5]])
    changed = sh.copy()
    changed.iloc[3] = [0.9, 0.1]
    assert R.rolling_mean(sh, 2).iloc[3].tolist() == R.rolling_mean(changed, 2).iloc[3].tolist()


def test_rolling_mean_keeps_stocks_apart():
    sh = pd.concat([_sh([[0.2, 0.8]] * 3, "X"), _sh([[0.6, 0.4]] * 3, "Y")])
    f = R.rolling_mean(sh, 2)
    assert f.loc[("Y", DAYS[2])].tolist() == pytest.approx([0.6, 0.4])


def test_exponential_mean_hand_example_and_no_look_ahead():
    sh = _sh([[0.2, 0.8], [0.4, 0.6], [0.6, 0.4], [0.5, 0.5]])
    f = R.ewma_mean(sh, halflife=1, min_periods=2)
    assert f.iloc[:2].isna().all().all()
    # weights 1 on day 1 and 1/2 on day 0: (0.4 + 0.1) / 1.5
    assert f.iloc[2].tolist() == pytest.approx([1 / 3, 2 / 3])
    changed = sh.copy()
    changed.iloc[3] = [0.9, 0.1]
    assert R.ewma_mean(sh, 1, 2).iloc[3].tolist() == R.ewma_mean(changed, 1, 2).iloc[3].tolist()


def test_pooled_mean_shrinks_each_stock_to_the_cross_stock_mean():
    sh = pd.concat([_sh([[0.2, 0.8]] * 3, "X"), _sh([[0.6, 0.4]] * 3, "Y")])
    f = R.pooled_mean(sh, window=2, weight=0.25)
    # 0.25 * own (0.2) + 0.75 * mean of the two stocks (0.4)
    assert f.loc[("X", DAYS[2])].tolist() == pytest.approx([0.35, 0.65])
    assert R.pooled_mean(sh, 2, 1.0).loc[("Y", DAYS[2])].tolist() == pytest.approx([0.6, 0.4])


def test_calendar_rolling_mean_uses_only_expiry_days_for_an_expiry_day():
    sh = _sh([[0.1, 0.9], [0.5, 0.5], [0.3, 0.7], [0.5, 0.5], [0.5, 0.5], [0.0, 1.0]])
    expiry = pd.Series([True, False, True, False, False, True], index=DAYS)
    f = R.rolling_mean_calendar(sh, expiry, window=2, expiry_window=2)
    assert f.loc[("X", DAYS[5])].tolist() == pytest.approx([0.2, 0.8])   # mean of the two earlier expiry days
    assert f.loc[("X", DAYS[4])].tolist() == pytest.approx([0.5, 0.5])   # the two earlier ordinary days
    assert np.isnan(f.loc[("X", DAYS[2]), 0])                            # only one earlier expiry day


def test_best_of_scores_every_forecast_on_the_same_days():
    sh = _sh([[0.2, 0.8], [0.4, 0.6], [0.6, 0.4], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
    fcs = {"short": R.rolling_mean(sh, 1), "long": R.rolling_mean(sh, 3)}
    best, mse = R.best_of(sh, fcs, DAYS[0], DAYS[-1])
    # scored only on days 3-5, where both exist: the 1-day mean is exact on days 4 and 5
    a = sh.iloc[3:]
    assert mse["short"] == pytest.approx(float(((fcs["short"].iloc[3:] - a) ** 2).stack().mean()))
    assert best == "short" and mse["short"] < mse["long"]
