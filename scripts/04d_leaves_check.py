"""Validation-only check that the chosen LightGBM tree size is not at the edge of what was tried: trees of 3 and 5
leaves (and the chosen 7) with the other chosen settings, trained on 2016-2017 and stopped early on 2018-2019.
Output: results/leaves_check.json."""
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
    feats = FE.make_features(panel[panel["regime"] == "main"], cal).dropna(subset=FE.FEATURES)
    tr0, tr1 = cfg["sample"]["tune_train"]
    va0, va1 = cfg["sample"]["tune_valid"]
    tr = feats[(feats["date"] >= tr0) & (feats["date"] <= tr1)]
    va = feats[(feats["date"] >= va0) & (feats["date"] <= va1)]
    out = {}
    for leaves in (3, 5, tune["gbm"]["num_leaves"]):
        p = {**tune["gbm"], "num_leaves": leaves}
        m = G.fit_gbm(tr[FE.FEATURES], tr["share"], p, seed=cfg["seed"], rounds=5000,
                      valid=(va[FE.FEATURES], va["share"]), patience=200)
        out[str(leaves)] = {"rounds": int(m.best_iteration), "valid_l2": float(m.best_score["valid_0"]["l2"])}
        print(leaves, out[str(leaves)], flush=True)
    (C.ROOT / "results" / "leaves_check.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
