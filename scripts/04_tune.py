"""Choices fixed once before any test-period forecast, all on 2016-2019 only: the number of common factors in the
component model (Bai and Ng 2002 IC_p2 on 2016-2019 bins x stocks, complete days only); the windows of the rolling
mean and the component model, the half-life of the exponentially weighted mean and the weight of the pooled profile
(most accurate on 2018-2019); the linear model's penalty and the LightGBM settings (trained on 2016-2017, scored or
stopped early on 2018-2019). Output: results/tuning.json."""
from __future__ import annotations

import itertools
import json
import time

import numpy as np
import pandas as pd

from ivp import config as C
from ivp import features as FE
from ivp import panel as P
from ivp.models import bdf as D
from ivp.models import gbm as G
from ivp.models import linear as LN
from ivp.models import rolling as R

RM_WINDOWS = [10, 20, 40, 60, 120, 250, 375, 500]
HALFLIVES = [10, 20, 40, 60, 120, 250]
POOL_WEIGHTS = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
BDF_WINDOWS = [20, 40, 60, 120, 250]
BDF_MIN_PRESENT = 0.9
ALPHAS = [0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5]
GRID = {"num_leaves": [7, 15, 31], "learning_rate": [0.01, 0.03], "min_data_in_leaf": [50, 100, 300],
        "lambda_l2": [0.0, 10.0]}


def main() -> None:
    cfg = C.load_config()
    panel = pd.read_parquet(C.ROOT / "data" / "derived" / "panel.parquet")
    cal = pd.read_parquet(C.ROOT / "data" / "derived" / "calendar.parquet")
    main_ = panel[panel["regime"] == "main"]
    tr0, tr1 = cfg["sample"]["tune_train"]
    va0, va1 = cfg["sample"]["tune_valid"]

    sh = P.to_wide(main_)
    pre = sh[sh.index.get_level_values("date") <= pd.Timestamp(va1)]
    x = pre.stack().unstack("symbol").dropna()  # rows (date, bin) of days every stock traded
    n_factors = D.choose_factors(x.to_numpy(), max_factors=5)

    t0 = time.time()
    rm_window, rm_mse = R.best_window(sh, RM_WINDOWS, va0, va1)
    hl, ew_mse = R.best_of(sh, {h: R.ewma_mean(sh, h) for h in HALFLIVES}, va0, va1)
    pw, pool_mse = R.best_of(sh, {w: R.pooled_mean(sh, rm_window, w) for w in POOL_WEIGHTS}, va0, va1)
    bdf_window, bdf_mse = R.best_of(sh, {w: D.bdf_forecast(sh, w, n_factors, min_present=BDF_MIN_PRESENT)
                                         for w in BDF_WINDOWS}, va0, va1)
    print({"rm": rm_window, "ewma": hl, "pool": pw, "bdf": bdf_window, "seconds": round(time.time() - t0)},
          flush=True)

    feats = FE.make_features(main_, cal).dropna(subset=FE.FEATURES)
    train = feats[(feats["date"] >= tr0) & (feats["date"] <= tr1)]
    valid = feats[(feats["date"] >= va0) & (feats["date"] <= va1)]
    lin_mse = {}
    for a in ALPHAS:
        pred = LN.predict_linear(LN.fit_linear(train, train["share"], a), valid)
        lin_mse[a] = float(np.mean((pred - valid["share"].to_numpy()) ** 2))
    alpha = min(lin_mse, key=lin_mse.get)
    results = []
    for values in itertools.product(*GRID.values()):
        params = {**dict(zip(GRID, values)), "feature_fraction": 0.8}
        t0 = time.time()
        m = G.fit_gbm(train[FE.FEATURES], train["share"], params, seed=cfg["seed"], rounds=5000,
                      valid=(valid[FE.FEATURES], valid["share"]), patience=200)
        results.append({**params, "rounds": int(m.best_iteration), "valid_l2": float(m.best_score["valid_0"]["l2"]),
                        "seconds": round(time.time() - t0, 1)})
        print(results[-1], flush=True)
    best = min(results, key=lambda r: r["valid_l2"])
    keys = list(GRID) + ["feature_fraction"]
    out = {"bdf_factors": n_factors, "bdf_rows": int(len(x)), "bdf_stocks": int(x.shape[1]),
           "rm_window": int(rm_window), "rm_valid_mse": {str(k): v for k, v in rm_mse.items()},
           "ewma_halflife": int(hl), "ewma_valid_mse": {str(k): v for k, v in ew_mse.items()},
           "pool_weight": float(pw), "pool_valid_mse": {str(k): v for k, v in pool_mse.items()},
           "bdf_window": int(bdf_window), "bdf_min_present": BDF_MIN_PRESENT,
           "bdf_valid_mse": {str(k): v for k, v in bdf_mse.items()},
           "linear_alpha": alpha, "linear_valid_mse": {str(k): v for k, v in lin_mse.items()},
           "gbm": {k: best[k] for k in keys}, "gbm_rounds": best["rounds"], "grid": results,
           "train_rows": int(len(train)), "valid_rows": int(len(valid))}
    (C.ROOT / "results" / "tuning.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("bdf_factors", "rm_window", "ewma_halflife", "pool_weight", "bdf_window",
                                          "bdf_valid_mse", "linear_alpha", "linear_valid_mse", "gbm", "gbm_rounds")},
                     indent=1))


if __name__ == "__main__":
    main()
