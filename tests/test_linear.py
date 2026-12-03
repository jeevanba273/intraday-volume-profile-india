import numpy as np
import pandas as pd
import pytest

from ivp import features as FE
from ivp.models import linear as LN
from ivp.models import rolling as R
from tests.test_features import _cal, _panel


def test_best_window_picks_the_most_accurate_rolling_mean_on_the_given_days():
    days = pd.bdate_range("2020-01-01", periods=120)
    rng = np.random.default_rng(0)
    level = np.r_[np.full(60, 0.3), np.full(60, 0.6)]          # a level shift: short windows adapt faster
    rows = [[lv + 0.01 * rng.normal(), 1 - lv] for lv in level]
    sh = pd.DataFrame(rows, index=pd.MultiIndex.from_product([["A"], days], names=["symbol", "date"]), columns=[0, 1])
    sh = sh.div(sh.sum(axis=1), axis=0)
    best, mse = R.best_window(sh, [5, 40], start=days[60], end=days[-1])
    assert best == 5 and mse[5] < mse[40]


def test_linear_model_by_bin_recovers_a_bin_specific_relation():
    p = _panel(days=pd.bdate_range("2019-01-01", periods=200), k=3)
    f = FE.make_features(p, _cal(pd.bdate_range("2019-01-01", periods=200))).dropna(subset=FE.FEATURES)
    model = LN.fit_linear(f, f["share"], alpha=1.0)
    pred = LN.predict_linear(model, f)
    assert pred.shape == (len(f),) and np.isfinite(pred).all()
    assert set(model["models"]) == {0, 1, 2}                     # one regression per bin
    resid = f["share"].to_numpy() - pred
    assert np.mean(resid ** 2) <= np.var(f["share"].to_numpy())  # no worse than the mean


def test_linear_model_learns_an_expiry_effect_in_the_last_bin():
    days = pd.bdate_range("2019-01-01", periods=300)
    expiry = {d: (i % 20 == 19) for i, d in enumerate(days)}
    p = _panel(symbols=("A", "B"), days=days, expiry_bump=2.0, expiry=expiry)
    f = FE.make_features(p, _cal(days, expiry)).dropna(subset=FE.FEATURES)
    pred = LN.predict_linear(LN.fit_linear(f, f["share"], alpha=1.0), f)
    last = (f["bin"] == 2).to_numpy()
    on = pred[last & (f["expiry"] == 1).to_numpy()].mean()
    off = pred[last & (f["expiry"] == 0).to_numpy()].mean()
    assert on > off + 0.15


def _two_profiles(n=200, seed=1):
    days = pd.bdate_range("2019-01-01", periods=n)
    rng = np.random.default_rng(seed)
    rows = []
    for s, base in (("A", [0.6, 0.3, 0.1]), ("B", [0.1, 0.3, 0.6])):
        for d in days:
            x = np.clip(np.asarray(base) + 0.02 * rng.normal(size=3), 0.01, None)
            x = x / x.sum()
            for b in range(3):
                rows.append({"symbol": s, "date": d, "bin": b, "share": x[b], "day_volume": 1e5, "abs_ret": 0.01,
                             "regime": "main"})
    return pd.DataFrame(rows), days


def test_linear_model_per_stock_fits_each_stock_apart():
    p, days = _two_profiles()
    f = FE.make_features(p, _cal(days)).dropna(subset=FE.FEATURES)
    cols = FE.without("stock")
    model = LN.fit_linear(f, f["share"], alpha=1.0, features=cols, by_stock=True)
    assert set(model["models"]) == {(s, b) for s in (0, 1) for b in range(3)} and "stock" not in model["features"]
    pred = LN.predict_linear(model, f)
    a0 = ((f["stock"] == 0) & (f["bin"] == 0)).to_numpy()
    assert pred[a0].mean() == pytest.approx(0.6, abs=0.02)


def test_linear_model_uses_only_the_given_features():
    p, days = _two_profiles()
    f = FE.make_features(p, _cal(days)).dropna(subset=FE.FEATURES)
    model = LN.fit_linear(f, f["share"], alpha=1.0, features=FE.without("market"))
    assert not {"mkt_lag1", "mkt_mean20"} & set(model["features"]) and model["stocks"] == [0, 1]
    assert np.isfinite(LN.predict_linear(model, f)).all()
