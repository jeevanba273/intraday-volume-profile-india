"""Day-ahead forecasts of every model for the test years 2020-2025 and 2026 (to the end of the closing-auction
period). The learners are refit at each year end on all earlier days and frozen for the year; the 2026 fit also
forecasts the auction period without retraining:
- Linear: ridge per bin, pooled, penalty from 2018-2019;
- GBM: LightGBM, settings from 2018-2019, rounds by early stopping on the last training year, five seeds with row
  bagging, averaged;
- Lin+GBM: the same trees started from the linear model's forecast (fitting its residual), five seeds;
- LSTM: the network with its 2018-2019 settings, five seeds, averaged; LSTM-24: the same on the first 24 bins of
  each day (rescaled), fitted to 2025, for the auction period.
The rolling means, the exponentially weighted and pooled profiles and the component model need no fitting.
Output: results/forecasts/<model>.parquet (index symbol, date; one column per bin), rounds and timing."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from ivp import config as C
from ivp import features as FE
from ivp import panel as P
from ivp import pipeline as PL
from ivp.models import bdf as D
from ivp.models import lstm as LS
from ivp.models import rolling as R

SEEDS = 5


def lstm_year(X_seq, X_day, y, keys, train_end, start, end, n_stocks, k, seed0, net: dict) -> pd.DataFrame:
    tr = (keys["date"] <= train_end).to_numpy()
    te = ((keys["date"] >= start) & (keys["date"] <= end)).to_numpy()
    probs = np.zeros((te.sum(), k))
    for s in range(SEEDS):
        m = LS.fit_lstm(X_seq[tr], X_day[tr], y[tr], n_stocks=n_stocks, seed=seed0 + s, hidden=net["hidden"],
                        dropout=net["dropout"])
        probs += LS.predict_lstm(m, X_seq[te], X_day[te]) / SEEDS
    idx = pd.MultiIndex.from_frame(keys.loc[te, ["symbol", "date"]])
    return pd.DataFrame(probs, index=idx, columns=list(range(k)))


def benchmarks(sh: pd.DataFrame, cal: pd.DataFrame, tune: dict) -> dict[str, pd.DataFrame]:
    w = tune["rm_window"]
    return {"RM": R.rolling_mean(sh, w),
            "RM-cal": R.rolling_mean_calendar(sh, cal["expiry"], w, expiry_window=6),
            "RM-EW": R.ewma_mean(sh, tune["ewma_halflife"]),
            "RM-pool": R.pooled_mean(sh, w, tune["pool_weight"]),
            "BDF": D.bdf_forecast(sh, tune["bdf_window"], tune["bdf_factors"], min_present=tune["bdf_min_present"])}


def main(parts: set[str]) -> None:
    """`parts`: any of bench, trees, lingbm, lstm (all but lingbm when empty), so the network can run on the GPU
    beside the trees; lingbm refits only the trees started from the linear forecast."""
    parts = parts or {"bench", "trees", "lstm"}
    cfg = C.load_config()
    tune = json.loads((C.ROOT / "results" / "tuning.json").read_text())
    net = json.loads((C.ROOT / "results" / "tuning_lstm.json").read_text())["best"]
    panel = pd.read_parquet(C.ROOT / "data" / "derived" / "panel.parquet")
    cal = pd.read_parquet(C.ROOT / "data" / "derived" / "calendar.parquet")
    out = C.ROOT / "results" / "forecasts"
    out.mkdir(parents=True, exist_ok=True)
    sh = P.to_wide(panel)
    if "bench" in parts:
        for name, f in benchmarks(sh, cal, tune).items():
            f.to_parquet(out / f"{name}.parquet")
        print("benchmarks done", flush=True)
    a0, a1 = pd.Timestamp(cfg["sample"]["auction_start"]), pd.Timestamp(cfg["sample"]["auction_end"])
    spans = [(pd.Timestamp(f"{y - 1}-12-31"), pd.Timestamp(f"{y}-01-01"), a1 if y == 2026 else
              pd.Timestamp(f"{y}-12-31")) for y in cfg["sample"]["test_years"]]
    if "lstm" in parts:
        # the auction period with the network fitted, up to 2025, on the first 24 bins of each day (rescaled): the
        # same input and output shape as the shorter session, without using any day of the new regime
        S24 = LS.make_sequences(panel, cal, lookback=net["lookback"], n_bins=24)
        n_stocks = int(S24[3]["stock"].max()) + 1
        lstm_year(*S24, pd.Timestamp("2025-12-31"), a0, a1, n_stocks, 24, cfg["seed"], net).to_parquet(
            out / "LSTM-24.parquet")
        del S24
        X_seq, X_day, y, keys = LS.make_sequences(panel, cal, lookback=net["lookback"])
        log, res = [], []
        for train_end, start, end in spans:
            t0 = time.time()
            res.append(lstm_year(X_seq, X_day, y, keys, train_end, start, end, n_stocks, y.shape[1], cfg["seed"],
                                 net))
            log.append({"year": start.year, "lstm_s": round(time.time() - t0, 1)})
            print(log[-1], flush=True)
        pd.concat(res).to_parquet(out / "LSTM.parquet")
        (out / "timing_lstm.json").write_text(json.dumps(log, indent=1) + "\n")
    if "trees" in parts or "lingbm" in parts:
        feats = FE.make_features(panel, cal)
        ok = feats.dropna(subset=FE.FEATURES)
        names = ("GBM", "Linear", "Lin+GBM") if "trees" in parts else ("Lin+GBM",)
        res = {m: [] for m in names}
        log = []
        for train_end, start, end in spans:
            t0 = time.time()
            info, info_r = {}, {}
            if "GBM" in res:
                res["GBM"].append(PL.gbm_forecasts(feats, train_end, start, end, tune["gbm"], None, cfg["seed"],
                                                   seeds=SEEDS, info=info))
                res["Linear"].append(PL.linear_forecasts(feats, train_end, start, end, tune["linear_alpha"]))
            tr, te, fit, pred = PL.linear_fit_predict(feats, train_end, start, end, tune["linear_alpha"])
            base = pd.concat([pd.Series(fit, index=tr.index), pd.Series(pred, index=te.index)]).reindex(ok.index)
            # for choosing the rounds, the linear forecast of the last training year comes from a fit that excludes
            # that year, so that the trees stop on out-of-sample residuals
            before = train_end - pd.DateOffset(years=1)
            tr0, te0, fit0, pred0 = PL.linear_fit_predict(feats, before, before + pd.Timedelta(days=1), train_end,
                                                          tune["linear_alpha"])
            base_r = pd.concat([pd.Series(fit0, index=tr0.index), pd.Series(pred0, index=te0.index)]).reindex(ok.index)
            res["Lin+GBM"].append(PL.gbm_forecasts(feats, train_end, start, end, tune["gbm"], None, cfg["seed"],
                                                   seeds=SEEDS, base=base, base_for_rounds=base_r, info=info_r))
            log.append({"year": start.year, "gbm_rounds": info.get("rounds"), "lin_gbm_rounds": info_r["rounds"],
                        "trees_s": round(time.time() - t0, 1)})
            print(log[-1], flush=True)
        for m, p in res.items():
            pd.concat(p).to_parquet(out / f"{m}.parquet")
        name = "timing_trees.json" if "trees" in parts else "timing_lingbm.json"
        (out / name).write_text(json.dumps(log, indent=1) + "\n")


if __name__ == "__main__":
    import sys
    main(set(sys.argv[1:]))
