"""Feasibility check on 2020-2021 before the full run: rolling mean, its calendar version, the component model and
LightGBM (refit at the end of each year on all earlier data). Pass: LightGBM's mean squared error at least 3% below
the rolling mean's and below the component model's. Output: results/gate.json."""
from __future__ import annotations

import json

import pandas as pd

from ivp import config as C
from ivp import features as FE
from ivp import panel as P
from ivp import pipeline as PL
from ivp.evaluate import report as RP


def main() -> None:
    cfg = C.load_config()
    tune = json.loads((C.ROOT / "results" / "tuning.json").read_text())
    panel = pd.read_parquet(C.ROOT / "data" / "derived" / "panel.parquet")
    cal = pd.read_parquet(C.ROOT / "data" / "derived" / "calendar.parquet")
    sh = P.to_wide(panel)
    fcs = PL.benchmark_forecasts(sh, cal, tune["bdf_factors"])
    feats = FE.make_features(panel, cal)
    fcs["GBM"] = pd.concat([PL.gbm_forecasts(feats, f"{y - 1}-12-31", f"{y}-01-01", f"{y}-12-31", tune["gbm"],
                                             tune["gbm_rounds"], cfg["seed"]) for y in (2020, 2021)])
    dates = sh.index.get_level_values("date")
    test = (dates >= "2020-01-01") & (dates <= "2021-12-31")
    actual = sh[test]
    days = panel.groupby(["symbol", "date"])["day_vwap"].first()
    out = RP.model_losses(actual, {m: f[f.index.isin(actual.index)] for m, f in fcs.items()},
                          P.to_wide(panel, "vwap"), days)
    mean = out.mean().unstack()
    se = mean["se"]
    res = {"stock_days": int(len(out)), "mean": mean.round(6).to_dict("index"),
           "gbm_vs_rm_pct": float(100 * (1 - se["GBM"] / se["RM"])),
           "gbm_vs_bdf_pct": float(100 * (1 - se["GBM"] / se["BDF"])),
           "te_gbm_vs_rm_pct": float(100 * (1 - mean.loc["GBM", "te_bp"] / mean.loc["RM", "te_bp"]))}
    res["pass"] = bool(res["gbm_vs_rm_pct"] >= 3.0 and res["gbm_vs_bdf_pct"] > 0.0)
    (C.ROOT / "results" / "gate.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
