"""Gradient-boosted trees (LightGBM) pooled across stocks: one model predicts every stock's share of each bin."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd


def fit_gbm(X: pd.DataFrame, y: pd.Series, params: dict, seed: int, rounds: int = 1000,
            valid: tuple[pd.DataFrame, pd.Series] | None = None, patience: int | None = None,
            init: np.ndarray | None = None, valid_init: np.ndarray | None = None) -> lgb.Booster:
    """Squared-error boosting; `stock` is categorical. With `valid` and `patience`, stops early on the validation
    loss. With `init` (and `valid_init`), boosting starts from these values instead of the mean, so the trees fit
    the residual of a base forecast; predictions then exclude the base."""
    p = {"objective": "regression", "verbosity": -1, "seed": seed, "deterministic": True, "force_row_wise": True,
         "num_threads": 16, **params}
    cat = ["stock"] if "stock" in X.columns else "auto"
    train = lgb.Dataset(X, y, categorical_feature=cat, free_raw_data=False, init_score=init)
    if valid is None:
        return lgb.train(p, train, num_boost_round=rounds)
    v = lgb.Dataset(valid[0], valid[1], reference=train, categorical_feature=cat, init_score=valid_init)
    cb = [lgb.early_stopping(patience, verbose=False)] if patience else []
    return lgb.train(p, train, num_boost_round=rounds, valid_sets=[v], callbacks=cb)


def rounds_by_last_year(X: pd.DataFrame, y: pd.Series, dates: pd.Series, params: dict, seed: int,
                        max_rounds: int = 3000, patience: int = 200, init: np.ndarray | None = None) -> int:
    """Number of boosting rounds for a refit: trained on all but the last calendar year of the training rows,
    stopped early on that year (with a single training year: on its last quarter of dates)."""
    last = (dates.dt.year == dates.max().year).to_numpy()
    if last.all():
        uniq = dates.drop_duplicates().sort_values()
        last = (dates >= uniq.iloc[int(0.75 * len(uniq))]).to_numpy()
    tr_init = None if init is None else init[~last]
    va_init = None if init is None else init[last]
    m = fit_gbm(X[~last], y[~last], params, seed, rounds=max_rounds, valid=(X[last], y[last]), patience=patience,
                init=tr_init, valid_init=va_init)
    return max(1, int(m.best_iteration))


def predict_gbm(model: lgb.Booster, X: pd.DataFrame) -> pd.Series:
    return pd.Series(model.predict(X, num_iteration=model.best_iteration or None), index=X.index)


def normalise(pred: pd.Series) -> pd.Series:
    """Clip at zero and rescale so each stock-day's bins sum to one (index levels symbol, date, bin)."""
    p = pred.clip(lower=0.0)
    return p / p.groupby(level=["symbol", "date"]).transform("sum")
