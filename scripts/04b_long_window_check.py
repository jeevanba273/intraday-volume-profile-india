"""Validation-only check of one more input for LightGBM: the 250-day mean share of each bin (the stock's and the
market's), the information of the rolling-mean benchmark. Trained on 2017 (the first year with 250 earlier days)
and validated on 2018-2019, on the same rows for both input sets; the test years are not used.
Output: results/long_window_check.json."""
from __future__ import annotations

import json

import pandas as pd

from ivp import config as C
from ivp import features as FE
from ivp.models import gbm as G


def main() -> None:
    cfg = C.load_config()
    tune = json.loads((C.ROOT / "results" / "tuning.json").read_text())
    panel = pd.read_parquet(C.ROOT / "data" / "derived" / "panel.parquet")
    cal = pd.read_parquet(C.ROOT / "data" / "derived" / "calendar.parquet")
    main_ = panel[panel["regime"] == "main"]
    f = FE.make_features(main_, cal)
    w = main_.set_index(["symbol", "date", "bin"])["share"].unstack("bin").sort_index()
    m250 = w.groupby(level="symbol", group_keys=False).apply(lambda x: x.shift(1).rolling(250, min_periods=250).mean())
    m250 = m250.stack(future_stack=True).rename("mean250")
    m250.index = m250.index.set_names(["symbol", "date", "bin"])
    f = f.join(m250, on=["symbol", "date", "bin"])
    f["mkt_mean250"] = f.groupby(["date", "bin"])["mean250"].transform("mean")
    extra = ["mean250", "mkt_mean250"]
    ok = f.dropna(subset=FE.FEATURES + extra)
    tr = ok[(ok["date"] >= "2017-01-01") & (ok["date"] <= "2017-12-31")]
    va0, va1 = cfg["sample"]["tune_valid"]
    va = ok[(ok["date"] >= va0) & (ok["date"] <= va1)]
    a = va.set_index(["symbol", "date", "bin"])["share"]
    out = {}
    for name, cols in (("base_inputs", FE.FEATURES), ("with_250_day_means", FE.FEATURES + extra)):
        m = G.fit_gbm(tr[cols], tr["share"], tune["gbm"], seed=cfg["seed"], rounds=3000, valid=(va[cols], va["share"]),
                      patience=200)
        pred = G.predict_gbm(m, va[cols])
        pred.index = a.index
        out[name] = {"rounds": int(m.best_iteration), "mse_pp2": float(((G.normalise(pred) - a) * 100).pow(2).mean())}
    (C.ROOT / "results" / "long_window_check.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
