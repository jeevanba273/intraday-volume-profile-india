"""The network's settings, chosen like the other models' on 2016-2019 only: each configuration of a small grid
(hidden units, dropout, look-back) is trained on 2016-2017 with one seed and scored by the mean squared error of the
shares on 2018-2019. Output: results/tuning_lstm.json."""
from __future__ import annotations

import itertools
import json
import time

import numpy as np
import pandas as pd

from ivp import config as C
from ivp.models import lstm as LS

GRID = {"hidden": [32, 64, 128], "dropout": [0.1, 0.3], "lookback": [20, 40]}


def main() -> None:
    cfg = C.load_config()
    panel = pd.read_parquet(C.ROOT / "data" / "derived" / "panel.parquet")
    cal = pd.read_parquet(C.ROOT / "data" / "derived" / "calendar.parquet")
    main_ = panel[panel["regime"] == "main"]
    tr0, tr1 = (pd.Timestamp(d) for d in cfg["sample"]["tune_train"])
    va0, va1 = (pd.Timestamp(d) for d in cfg["sample"]["tune_valid"])
    seqs = {lb: LS.make_sequences(main_, cal, lookback=lb) for lb in GRID["lookback"]}
    results = []
    for hidden, dropout, lb in itertools.product(*GRID.values()):
        X_seq, X_day, y, keys = seqs[lb]
        d = keys["date"]
        tr = ((d >= tr0) & (d <= tr1)).to_numpy()
        va = ((d >= va0) & (d <= va1)).to_numpy()
        t0 = time.time()
        m = LS.fit_lstm(X_seq[tr], X_day[tr], y[tr], n_stocks=int(keys["stock"].max()) + 1, seed=cfg["seed"],
                        hidden=hidden, dropout=dropout)
        p = LS.predict_lstm(m, X_seq[va], X_day[va])
        results.append({"hidden": hidden, "dropout": dropout, "lookback": lb,
                        "valid_mse_pp2": float((((p - y[va]) * 100) ** 2).mean()),
                        "valid_slicing": float(-(y[va] * np.log(np.clip(p, 1e-12, None))).sum(axis=1).mean()),
                        "seconds": round(time.time() - t0, 1)})
        print(results[-1], flush=True)
    best = min(results, key=lambda r: r["valid_mse_pp2"])
    out = {"best": {k: best[k] for k in GRID}, "grid": results, "valid_rows": int(va.sum())}
    (C.ROOT / "results" / "tuning_lstm.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["best"]))


if __name__ == "__main__":
    main()
