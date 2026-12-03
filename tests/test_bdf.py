import numpy as np
import pandas as pd
import pytest

from ivp.models import bdf as D
from ivp.models import rolling as R

DAYS = pd.bdate_range("2020-01-01", periods=8)
PROFILE = np.array([0.4, 0.1, 0.2, 0.3])


def _panel(symbols=("A", "B", "C"), noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    rows, idx = [], []
    for s in symbols:
        for d in DAYS:
            x = np.clip(PROFILE + noise * rng.normal(size=4), 0.01, None)
            rows.append(x / x.sum())
            idx.append((s, d))
    return pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(idx, names=["symbol", "date"]), columns=range(4))


def test_bdf_returns_a_profile_shared_by_every_stock_and_day():
    f = D.bdf_forecast(_panel(), window=3, n_factors=1)
    assert f.loc[("B", DAYS[5])].to_numpy() == pytest.approx(PROFILE)
    assert f.loc[("A", DAYS[2])].isna().all()  # fewer than `window` earlier days


def test_bdf_has_no_look_ahead_and_rows_sum_to_one():
    sh = _panel(noise=0.05)
    changed = sh.copy()
    changed.loc[("A", DAYS[6])] = [0.7, 0.1, 0.1, 0.1]
    a, b = D.bdf_forecast(sh, 3), D.bdf_forecast(changed, 3)
    assert a.loc[:, :].xs(DAYS[6], level="date").to_numpy() == pytest.approx(b.xs(DAYS[6], level="date").to_numpy())
    assert a.dropna().sum(axis=1).to_numpy() == pytest.approx(1.0)


def test_a_stock_missing_a_window_day_gets_its_rolling_mean():
    sh = _panel(noise=0.05).drop(index=("C", DAYS[4]))
    f = D.bdf_forecast(sh, window=3)
    rm = R.rolling_mean(sh, window=3)
    assert f.loc[("C", DAYS[6])].to_numpy() == pytest.approx(rm.loc[("C", DAYS[6])].to_numpy())


def test_bins_missing_in_the_window_are_left_out():
    sh = _panel()
    sh.loc[sh.index.get_level_values("date") >= DAYS[4], 3] = np.nan        # a shorter session from day 4
    sh.loc[sh.index.get_level_values("date") >= DAYS[4], [0, 1, 2]] = PROFILE[:3] / PROFILE[:3].sum()
    f = D.bdf_forecast(sh, window=3)
    row = f.loc[("A", DAYS[6])]
    assert np.isnan(row[3]) and row[[0, 1, 2]].to_numpy() == pytest.approx(PROFILE[:3] / PROFILE[:3].sum())


def test_choose_factors_finds_two_strong_factors():
    rng = np.random.default_rng(1)
    F, L = rng.normal(size=(400, 2)), rng.normal(size=(30, 2))
    X = F @ L.T + 0.1 * rng.normal(size=(400, 30))
    assert D.choose_factors(X, max_factors=5) == 2


def test_a_stock_with_most_window_days_has_its_gaps_filled_by_its_window_mean():
    days = pd.bdate_range("2020-01-01", periods=14)
    rng = np.random.default_rng(3)
    rows, idx = [], []
    for s in ("A", "B", "C"):
        for d in days:
            x = np.clip(PROFILE + 0.05 * rng.normal(size=4), 0.01, None)
            rows.append(x / x.sum())
            idx.append((s, d))
    sh = pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(idx, names=["symbol", "date"]), columns=range(4))
    gap = sh.drop(index=("C", days[8]))
    window = [d for d in days[2:12] if d != days[8]]
    filled = sh.copy()
    filled.loc[("C", days[8])] = gap.loc["C"].loc[window].mean().to_numpy()
    got = D.bdf_forecast(gap, window=10, min_present=0.9).loc[("C", days[12])].to_numpy()
    want = D.bdf_forecast(filled, window=10).loc[("C", days[12])].to_numpy()
    assert got == pytest.approx(want)
    assert not np.allclose(got, R.rolling_mean(gap, 10).loc[("C", days[12])].to_numpy())
