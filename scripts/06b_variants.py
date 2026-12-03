"""Variants that test where the gains come from, on the main test years (one LightGBM seed each, rounds by early
stopping on the last training year at every refit, same settings as the main models):
- input groups left out of the linear model and LightGBM: market profile, volume and return, calendar, stock;
- no pooling: one linear model per stock and bin, one LightGBM per stock;
- LightGBM trained only from January 2020 (after the move to physical settlement), test years 2021 on;
- the first version of the network (own shares and calendar only, 64 units, 20 days, fixed in advance), 5 seeds;
- LightGBM with all inputs and one seed (the reference for the variants).
Output: results/forecasts/variants/<name>.parquet."""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from ivp import config as C
from ivp import features as FE
from ivp import pipeline as PL
from ivp.models import lstm as LS

GROUPS = ["market", "volume", "calendar", "stock"]


def years(cfg, first=None):
    a1 = pd.Timestamp(cfg["sample"]["auction_end"])
    for y in cfg["sample"]["test_years"]:
        if first is None or y >= first:
            yield (pd.Timestamp(f"{y - 1}-12-31"), pd.Timestamp(f"{y}-01-01"),
                   a1 if y == 2026 else pd.Timestamp(f"{y}-12-31"))


def per_stock_gbm(feats, tr_end, start, end, params, seed) -> pd.DataFrame:
    cols = FE.without("stock")
    parts = []
    for _, g in feats.groupby("symbol"):
        if (g["date"] <= tr_end).sum() == 0 or ((g["date"] >= start) & (g["date"] <= end)).sum() == 0:
            continue
        parts.append(PL.gbm_forecasts(g, tr_end, start, end, params, None, seed, features=cols))
    return pd.concat(parts)


def main(only: list[str]) -> None:
    cfg = C.load_config()
    tune = json.loads((C.ROOT / "results" / "tuning.json").read_text())
    panel = pd.read_parquet(C.ROOT / "data" / "derived" / "panel.parquet")
    cal = pd.read_parquet(C.ROOT / "data" / "derived" / "calendar.parquet")
    out = C.ROOT / "results" / "forecasts" / "variants"
    out.mkdir(parents=True, exist_ok=True)
    feats = FE.make_features(panel, cal)
    p, a, seed = tune["gbm"], tune["linear_alpha"], cfg["seed"]
    jobs = {"GBM-1seed": lambda e, s, t: PL.gbm_forecasts(feats, e, s, t, p, None, seed),
            "Linear-by-stock": lambda e, s, t: PL.linear_forecasts(feats, e, s, t, a, features=FE.without("stock"),
                                                                    by_stock=True),
            "GBM-by-stock": lambda e, s, t: per_stock_gbm(feats, e, s, t, p, seed)}
    for g in GROUPS:
        cols = FE.without(g)
        jobs[f"Linear-no-{g}"] = (lambda c: lambda e, s, t: PL.linear_forecasts(feats, e, s, t, a, features=c))(cols)
        jobs[f"GBM-no-{g}"] = (lambda c: lambda e, s, t: PL.gbm_forecasts(feats, e, s, t, p, None, seed,
                                                                          features=c))(cols)
    for name, job in jobs.items():
        if only and name not in only:
            continue
        t0 = time.time()
        pd.concat([job(e, s, t) for e, s, t in years(cfg)]).to_parquet(out / f"{name}.parquet")
        print(name, round(time.time() - t0, 1), flush=True)
    if not only or "GBM-from-2020" in only:
        parts = [PL.gbm_forecasts(feats, e, s, t, p, None, seed, train_start="2020-01-01")
                 for e, s, t in years(cfg, first=2021)]
        pd.concat(parts).to_parquet(out / "GBM-from-2020.parquet")
        print("GBM-from-2020 done", flush=True)
    if not only or "LSTM-own" in only:
        S = LS.make_sequences(panel, cal, lookback=20, full=False)
        n_stocks, k = int(S[3]["stock"].max()) + 1, S[2].shape[1]
        net = {"hidden": 64, "dropout": 0.1}
        from importlib import import_module
        F = import_module("06_forecasts")
        parts = [F.lstm_year(*S, e, s, t, n_stocks, k, seed, net) for e, s, t in years(cfg)]
        pd.concat(parts).to_parquet(out / "LSTM-own.parquet")
        print("LSTM-own done", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(C.ROOT / "scripts"))
    main(sys.argv[1:])
