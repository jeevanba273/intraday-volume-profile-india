import numpy as np
import pandas as pd
import pytest

from ivp import features as FE
from ivp.models import gbm as G

DAYS = pd.bdate_range("2020-01-01", periods=30)


def _panel(symbols=("A", "B"), days=DAYS, k=3, seed=0, expiry_bump=0.0, expiry=None):
    rng = np.random.default_rng(seed)
    rows = []
    for s in symbols:
        for d in days:
            x = rng.uniform(0.5, 1.5, k)
            if expiry is not None and expiry.get(d, False):
                x[-1] += expiry_bump
            x = x / x.sum()
            vol = float(rng.uniform(1e5, 2e5))
            for b in range(k):
                rows.append({"symbol": s, "date": d, "bin": b, "share": x[b], "day_volume": vol,
                             "abs_ret": float(rng.uniform(0, 0.02)), "regime": "main"})
    return pd.DataFrame(rows)


def _cal(days=DAYS, expiry=None):
    f = pd.DataFrame(index=pd.DatetimeIndex(days, name="date"))
    f["weekday"] = f.index.weekday
    for c in ("expiry", "pre_expiry", "index_expiry", "month_end", "pre_holiday", "post_holiday"):
        f[c] = False
    if expiry is not None:
        f["expiry"] = [bool(expiry.get(d, False)) for d in f.index]
    return f


def test_features_have_no_look_ahead():
    p = _panel()
    changed = p.copy()
    t = DAYS[25]
    m = changed["date"] == t
    changed.loc[m, ["share", "day_volume", "abs_ret"]] = [0.9, 9e9, 0.5]
    a = FE.make_features(p, _cal()).loc[lambda d: d["date"] == t, FE.FEATURES]
    b = FE.make_features(changed, _cal()).loc[lambda d: d["date"] == t, FE.FEATURES]
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_lags_follow_the_stocks_kept_days_and_market_features_average_stocks():
    p = _panel()
    p = p[~((p["symbol"] == "A") & (p["date"] == DAYS[10]))]          # A's day 10 was dropped
    f = FE.make_features(p, _cal()).set_index(["symbol", "date", "bin"])
    share = p.set_index(["symbol", "date", "bin"])["share"]
    assert f.loc[("A", DAYS[11], 2), "lag1"] == pytest.approx(share[("A", DAYS[9], 2)])
    assert f.loc[("A", DAYS[11], 2), "lag2"] == pytest.approx(share[("A", DAYS[8], 2)])
    both = f.xs(DAYS[25], level="date").xs(1, level="bin")["lag1"]
    assert f.loc[("B", DAYS[25], 1), "mkt_lag1"] == pytest.approx(both.mean())
    assert list(FE.make_features(p, _cal()).columns[:3]) == ["symbol", "date", "bin"]


def test_weekday_enters_as_five_dummies():
    f = FE.make_features(_panel(), _cal())
    assert "weekday" not in FE.FEATURES and [f"wd{i}" for i in range(5)] == [c for c in FE.FEATURES if c[:2] == "wd"]
    day = f[f["date"] == DAYS[6]].iloc[0]                        # 9 January 2020, a Thursday
    assert [int(day[f"wd{i}"]) for i in range(5)] == [0, 0, 0, 1, 0]


def test_feature_groups_cover_the_inputs_once():
    groups = FE.GROUPS
    assert set(groups) == {"own", "market", "volume", "calendar", "stock"}
    flat = [c for g in groups.values() for c in g]
    assert sorted(flat) == sorted(c for c in FE.FEATURES if c != "bin") and len(flat) == len(set(flat))
    assert FE.without("market") == [c for c in FE.FEATURES if c not in ("mkt_lag1", "mkt_mean20")]


def test_normalise_makes_each_stock_day_sum_to_one():
    idx = pd.MultiIndex.from_tuples([("A", DAYS[0], 0), ("A", DAYS[0], 1), ("B", DAYS[0], 0), ("B", DAYS[0], 1)],
                                    names=["symbol", "date", "bin"])
    out = G.normalise(pd.Series([1.0, 3.0, -1.0, 2.0], index=idx))
    assert out.tolist() == pytest.approx([0.25, 0.75, 0.0, 1.0])


def test_gbm_learns_an_expiry_day_effect():
    days = pd.bdate_range("2019-01-01", periods=400)
    expiry = {d: (i % 20 == 19) for i, d in enumerate(days)}
    p = _panel(symbols=("A", "B", "C"), days=days, expiry_bump=2.0, expiry=expiry)
    f = FE.make_features(p, _cal(days, expiry)).dropna(subset=FE.FEATURES)
    model = G.fit_gbm(f[FE.FEATURES], f["share"], {"num_leaves": 7, "learning_rate": 0.1, "min_data_in_leaf": 20},
                      seed=0, rounds=200)
    pred = G.predict_gbm(model, f[FE.FEATURES])
    last = f["bin"] == 2
    on = pred[last & f["expiry"]].mean()
    off = pred[last & ~f["expiry"]].mean()
    assert on > off + 0.15
