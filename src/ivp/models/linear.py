"""A linear benchmark for the machine-learning models: one ridge regression per bin, pooled across stocks, on the
same features as LightGBM (the stock entering as dummy variables), so that any extra accuracy of the trees comes
from nonlinearity and interactions rather than from the inputs or the pooling. Variants: a subset of the features,
and one regression per stock and bin (no pooling)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from ivp.features import FEATURES


def _design(f: pd.DataFrame, numeric: list[str], stocks: list[int] | None) -> np.ndarray:
    x = f[numeric].to_numpy(dtype=float)
    if stocks is None:
        return x
    dummies = (f["stock"].to_numpy()[:, None] == np.asarray(stocks)[None, :]).astype(float)
    return np.c_[x, dummies]


def _fit(x: np.ndarray, y: np.ndarray, alpha: float):
    sc = StandardScaler().fit(x)
    return sc, Ridge(alpha=alpha).fit(sc.transform(x), y)


def fit_linear(f: pd.DataFrame, y: pd.Series, alpha: float = 1.0, features: list[str] | None = None,
               by_stock: bool = False) -> dict:
    """Per bin (or per stock and bin with `by_stock`): a scaler and a ridge regression of the share on the numeric
    features, plus stock dummies when `stock` is among the features of a pooled model."""
    features = FEATURES if features is None else features
    numeric = [c for c in features if c not in ("bin", "stock")]
    stocks = sorted(f["stock"].unique())
    dummies = None if (by_stock or "stock" not in features) else stocks
    keys = ["stock", "bin"] if by_stock else ["bin"]
    models = {}
    for key, g in f.groupby(keys):
        key = tuple(int(k) for k in key) if by_stock else int(key[0] if isinstance(key, tuple) else key)
        models[key] = _fit(_design(g, numeric, dummies), y.loc[g.index].to_numpy(), alpha)
    return {"features": numeric + (["stock"] if dummies is not None else []), "numeric": numeric,
            "stocks": stocks, "dummies": dummies, "by_stock": by_stock, "models": models}


def predict_linear(model: dict, f: pd.DataFrame) -> np.ndarray:
    out = np.full(len(f), np.nan)
    bins = f["bin"].to_numpy()
    stock = f["stock"].to_numpy()
    for key, (sc, reg) in model["models"].items():
        m = ((stock == key[0]) & (bins == key[1])) if model["by_stock"] else (bins == key)
        if m.any():
            out[m] = reg.predict(sc.transform(_design(f[m], model["numeric"], model["dummies"])))
    return out
