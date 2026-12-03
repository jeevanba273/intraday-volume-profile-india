"""Forecasts of every model in the layout the losses use: index (symbol, date), one column per bin."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ivp import features as FE
from ivp.models import bdf as D
from ivp.models import gbm as G
from ivp.models import rolling as R

WINDOW = 20


def align_to_actual(fc: pd.DataFrame, actual: pd.DataFrame) -> pd.DataFrame:
    """Keep the bins each actual day has (a shorter session drops the last bin) and renormalise to one."""
    f, a = fc.align(actual, join="inner")
    f = f.where(a.notna())
    return f.div(f.sum(axis=1), axis=0)


def benchmark_forecasts(sh: pd.DataFrame, cal: pd.DataFrame, n_factors: int, rm_window: int = WINDOW,
                        bdf_window: int = WINDOW) -> dict[str, pd.DataFrame]:
    """Rolling mean, its calendar version and the component model over the whole panel (no fitting involved)."""
    return {"RM": R.rolling_mean(sh, rm_window),
            "RM-cal": R.rolling_mean_calendar(sh, cal["expiry"], rm_window, expiry_window=6),
            "BDF": D.bdf_forecast(sh, bdf_window, n_factors)}


BAGGING = {"bagging_fraction": 0.8, "bagging_freq": 1}  # with several seeds, each tree sees 80% of the rows


def _split(feats: pd.DataFrame, train_end: str, start: str, end: str, train_start: str | None = None):
    """Complete feature rows (all of FEATURES present, so every variant is fitted and scored on the same rows)
    dated in [train_start, train_end] and in [start, end]."""
    ok = feats.dropna(subset=FE.FEATURES)
    d = ok["date"]
    tr = d <= pd.Timestamp(train_end)
    if train_start is not None:
        tr &= d >= pd.Timestamp(train_start)
    te = (d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))
    return ok[tr], ok[te]


def _wide(test: pd.DataFrame, pred) -> pd.DataFrame:
    s = pd.Series(pred, index=pd.MultiIndex.from_frame(test[["symbol", "date", "bin"]]))
    return G.normalise(s).unstack("bin")


def linear_fit_predict(feats: pd.DataFrame, train_end: str, start: str, end: str, alpha: float,
                       features: list[str] | None = None, by_stock: bool = False,
                       train_start: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, object, object]:
    """The ridge model fitted on the training rows; returns (train rows, test rows, fitted values, forecasts)."""
    from ivp.models import linear as LN
    train, test = _split(feats, train_end, start, end, train_start)
    model = LN.fit_linear(train, train["share"], alpha, features=features, by_stock=by_stock)
    return train, test, LN.predict_linear(model, train), LN.predict_linear(model, test)


def linear_forecasts(feats: pd.DataFrame, train_end: str, start: str, end: str, alpha: float,
                     features: list[str] | None = None, by_stock: bool = False,
                     train_start: str | None = None) -> pd.DataFrame:
    """Fit the per-bin (or per-stock-and-bin) ridge regressions on the complete feature rows dated up to
    `train_end`, forecast [start, end]."""
    _, test, _, pred = linear_fit_predict(feats, train_end, start, end, alpha, features, by_stock, train_start)
    return _wide(test, pred)


def gbm_forecasts(feats: pd.DataFrame, train_end: str, start: str, end: str, params: dict, rounds: int | None,
                  seed: int, seeds: int = 1, features: list[str] | None = None, base: pd.Series | None = None,
                  train_start: str | None = None, max_rounds: int = 3000, patience: int = 200,
                  info: dict | None = None, base_for_rounds: pd.Series | None = None) -> pd.DataFrame:
    """Fit LightGBM on the complete feature rows dated up to `train_end` (from `train_start` if given) and forecast
    the days in [start, end]. `rounds=None`: the number of rounds is set by early stopping on the last training
    year (see gbm.rounds_by_last_year), then the model is refitted on all training rows. `seeds` > 1: that many
    models with row bagging and seeds seed, seed + 1, ..., averaged. `base`: a forecast per feature row (index as
    `feats`) from which the trees start, fitting its residual (the forecast adds it back). `base_for_rounds`: the
    base used only to choose the number of rounds, which should be out of sample on the last training year (a base
    fitted on that year would leave in-sample residuals to stop on); defaults to `base`."""
    features = FE.FEATURES if features is None else features
    train, test = _split(feats, train_end, start, end, train_start)
    p = {**params, **BAGGING} if seeds > 1 else params
    b_tr = None if base is None else base.loc[train.index].to_numpy()
    if rounds is None:
        b_r = b_tr if base_for_rounds is None else base_for_rounds.loc[train.index].to_numpy()
        rounds = G.rounds_by_last_year(train[features], train["share"], train["date"], p, seed, max_rounds, patience,
                                       init=b_r)
    if info is not None:
        info["rounds"] = rounds
    pred = np.zeros(len(test))
    for i in range(seeds):
        model = G.fit_gbm(train[features], train["share"], p, seed + i, rounds=rounds, init=b_tr)
        pred += G.predict_gbm(model, test[features]).to_numpy() / seeds
    if base is not None:
        pred += base.loc[test.index].to_numpy()
    return _wide(test, pred)
