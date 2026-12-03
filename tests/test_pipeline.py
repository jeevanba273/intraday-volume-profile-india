import numpy as np
import pandas as pd
import pytest

from ivp import features as FE
from ivp import pipeline as PL
from ivp.models import gbm as G
from tests.test_features import _cal, _panel

DAYS = pd.bdate_range("2019-06-03", periods=80)


def test_gbm_forecasts_never_train_on_dates_after_train_end(monkeypatch):
    feats = FE.make_features(_panel(days=DAYS), _cal(DAYS))
    seen = {}
    real_fit = G.fit_gbm

    def spy(X, y, params, seed, rounds=1000, **kw):
        seen["max_date"] = feats.loc[X.index, "date"].max()
        return real_fit(X, y, params, seed, rounds=5)

    monkeypatch.setattr(G, "fit_gbm", spy)
    fc = PL.gbm_forecasts(feats, train_end="2019-08-30", start="2019-09-02", end="2019-09-20",
                          params={"num_leaves": 3}, rounds=5, seed=0)
    assert seen["max_date"] <= pd.Timestamp("2019-08-30")
    dates = fc.index.get_level_values("date")
    assert dates.min() >= pd.Timestamp("2019-09-02") and dates.max() <= pd.Timestamp("2019-09-20")
    assert fc.sum(axis=1).to_numpy() == pytest.approx(1.0)


def test_linear_forecasts_never_train_on_dates_after_train_end(monkeypatch):
    from ivp.models import linear as LN
    feats = FE.make_features(_panel(days=DAYS), _cal(DAYS))
    seen = {}
    real_fit = LN.fit_linear

    def spy(f, y, alpha=1.0, **kw):
        seen["max_date"] = f["date"].max()
        return real_fit(f, y, alpha, **kw)

    monkeypatch.setattr(LN, "fit_linear", spy)
    fc = PL.linear_forecasts(feats, train_end="2019-08-30", start="2019-09-02", end="2019-09-20", alpha=1.0)
    assert seen["max_date"] <= pd.Timestamp("2019-08-30")
    assert fc.index.get_level_values("date").min() >= pd.Timestamp("2019-09-02")
    assert fc.sum(axis=1).to_numpy() == pytest.approx(1.0)


def test_benchmarks_use_the_chosen_windows():
    days = pd.bdate_range("2020-01-01", periods=30)
    p = _panel(days=days)
    sh = p.set_index(["symbol", "date", "bin"])["share"].unstack("bin")
    fc = PL.benchmark_forecasts(sh, _cal(days), n_factors=1, rm_window=5, bdf_window=8)
    assert fc["RM"].groupby(level="symbol").apply(lambda g: g.notna().all(axis=1).idxmax()[1]).tolist() == [days[5]] * 2
    assert fc["BDF"].notna().any(axis=1).groupby(level="symbol").sum().min() >= 30 - 8


def test_auction_forecasts_drop_the_last_bin_and_sum_to_one():
    idx = pd.MultiIndex.from_tuples([("A", pd.Timestamp("2026-07-31")), ("A", pd.Timestamp("2026-08-03"))],
                                    names=["symbol", "date"])
    fc = pd.DataFrame([[0.5, 0.3, 0.2], [0.5, 0.3, 0.2]], index=idx, columns=[0, 1, 2])
    actual = pd.DataFrame([[0.4, 0.4, 0.2], [0.6, 0.4, np.nan]], index=idx, columns=[0, 1, 2])
    out = PL.align_to_actual(fc, actual)
    assert out.iloc[0].tolist() == pytest.approx([0.5, 0.3, 0.2])
    assert out.iloc[1, :2].tolist() == pytest.approx([0.625, 0.375]) and np.isnan(out.iloc[1, 2])


def test_gbm_rounds_come_from_early_stopping_on_the_last_training_year():
    days = pd.bdate_range("2018-01-01", "2019-12-31")
    feats = FE.make_features(_panel(days=days), _cal(days)).dropna(subset=FE.FEATURES)
    X, y, d = feats[FE.FEATURES], feats["share"], feats["date"]
    params = {"num_leaves": 3, "learning_rate": 0.1, "min_data_in_leaf": 20}
    n = G.rounds_by_last_year(X, y, d, params, seed=0, max_rounds=60, patience=10)
    last = (d.dt.year == 2019).to_numpy()
    ref = G.fit_gbm(X[~last], y[~last], params, 0, rounds=60, valid=(X[last], y[last]), patience=10)
    assert n == max(1, ref.best_iteration)


def test_gbm_with_an_initial_score_fits_the_residual():
    days = pd.bdate_range("2019-01-01", periods=60)
    feats = FE.make_features(_panel(days=days), _cal(days)).dropna(subset=FE.FEATURES)
    y = feats["share"]
    m = G.fit_gbm(feats[FE.FEATURES], y, {"num_leaves": 3, "learning_rate": 0.1}, 0, rounds=20, init=y.to_numpy())
    assert np.abs(G.predict_gbm(m, feats[FE.FEATURES]).to_numpy()).max() < 1e-6


def test_gbm_forecasts_average_seeds_respect_train_start_and_add_the_base(monkeypatch):
    feats = FE.make_features(_panel(days=DAYS), _cal(DAYS))
    seen = []
    real_fit = G.fit_gbm

    def spy(X, y, params, seed, rounds=1000, **kw):
        seen.append({"seed": seed, "min_date": feats.loc[X.index, "date"].min(), "init": kw.get("init") is not None,
                     "bagging": params.get("bagging_fraction")})
        return real_fit(X, y, params, seed, rounds=3, **kw)

    monkeypatch.setattr(G, "fit_gbm", spy)
    ok = feats.dropna(subset=FE.FEATURES)
    base = pd.Series(0.3, index=ok.index)
    fc = PL.gbm_forecasts(feats, train_end="2019-08-30", start="2019-09-02", end="2019-09-20",
                          params={"num_leaves": 3}, rounds=3, seed=7, seeds=3, train_start="2019-07-15", base=base)
    assert [s["seed"] for s in seen] == [7, 8, 9] and all(s["init"] for s in seen)
    assert all(s["bagging"] == 0.8 for s in seen)
    assert min(s["min_date"] for s in seen) >= pd.Timestamp("2019-07-15")
    assert fc.sum(axis=1).to_numpy() == pytest.approx(1.0)


def test_linear_forecasts_per_stock_and_from_a_start_date(monkeypatch):
    from ivp.models import linear as LN
    feats = FE.make_features(_panel(days=DAYS), _cal(DAYS))
    seen = {}
    real_fit = LN.fit_linear

    def spy(f, y, alpha=1.0, **kw):
        seen.update(kw, min_date=f["date"].min())
        return real_fit(f, y, alpha, **kw)

    monkeypatch.setattr(LN, "fit_linear", spy)
    fc = PL.linear_forecasts(feats, "2019-08-30", "2019-09-02", "2019-09-20", alpha=1.0,
                             features=FE.without("stock"), by_stock=True, train_start="2019-07-15")
    assert seen["by_stock"] and "stock" not in seen["features"] and seen["min_date"] >= pd.Timestamp("2019-07-15")
    assert fc.sum(axis=1).to_numpy() == pytest.approx(1.0)


def test_gbm_rounds_with_one_training_year_stop_on_its_last_quarter():
    days = pd.bdate_range("2019-01-01", "2019-12-31")
    feats = FE.make_features(_panel(days=days), _cal(days)).dropna(subset=FE.FEATURES)
    X, y, d = feats[FE.FEATURES], feats["share"], feats["date"]
    params = {"num_leaves": 3, "learning_rate": 0.1, "min_data_in_leaf": 20}
    n = G.rounds_by_last_year(X, y, d, params, seed=0, max_rounds=60, patience=10)
    cut = d.drop_duplicates().sort_values().iloc[int(0.75 * d.nunique())]
    last = (d >= cut).to_numpy()
    ref = G.fit_gbm(X[~last], y[~last], params, 0, rounds=60, valid=(X[last], y[last]), patience=10)
    assert n == max(1, ref.best_iteration)


def test_gbm_rounds_can_use_a_separate_base_that_is_out_of_sample_on_the_last_training_year(monkeypatch):
    feats = FE.make_features(_panel(days=DAYS), _cal(DAYS))
    ok = feats.dropna(subset=FE.FEATURES)
    seen = {}
    real = G.rounds_by_last_year

    def spy(X, y, dates, params, seed, max_rounds=3000, patience=200, init=None):
        seen["init"] = init
        return 3

    monkeypatch.setattr(G, "rounds_by_last_year", spy)
    base = pd.Series(0.3, index=ok.index)
    base_rounds = pd.Series(0.7, index=ok.index)
    PL.gbm_forecasts(feats, "2019-08-30", "2019-09-02", "2019-09-20", {"num_leaves": 3}, None, 0, base=base,
                     base_for_rounds=base_rounds)
    assert seen["init"] is not None and np.allclose(seen["init"], 0.7)
