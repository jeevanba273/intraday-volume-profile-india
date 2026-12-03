"""Where the gains come from: each variant of stage 06b against the rolling mean and against its reference
(LightGBM variants against the one-seed LightGBM with all inputs, linear variants against the linear model, the
first network against the network), on the stock-days of the main test sample that every model in the comparison
forecasts. For LightGBM trained from 2020: test years 2021 on, with the closing-half-hour bias on expiry days.
Output: results/eval/variants.json."""
from __future__ import annotations

import json

import pandas as pd

from ivp import config as C
from ivp import pipeline as PL
from ivp.evaluate import losses as L
from ivp.evaluate import report as RP
from ivp.evaluate import tests as T

REFS = {"GBM-1seed": "RM", "Linear-by-stock": "Linear", "GBM-by-stock": "GBM-1seed", "GBM-from-2020": "GBM-1seed",
        "LSTM-own": "LSTM", **{f"Linear-no-{g}": "Linear" for g in ("market", "volume", "calendar", "stock")},
        **{f"GBM-no-{g}": "GBM-1seed" for g in ("market", "volume", "calendar", "stock")}}


def main() -> None:
    cfg = C.load_config()
    panel = pd.read_parquet(C.ROOT / "data" / "derived" / "panel.parquet")
    cal = pd.read_parquet(C.ROOT / "data" / "derived" / "calendar.parquet")
    fc, sh, vw, dv = RP.load_inputs(panel, C.ROOT / "results" / "forecasts", ["RM", "Linear", "LSTM"])
    vdir = C.ROOT / "results" / "forecasts" / "variants"
    for name in REFS:
        f = pd.read_parquet(vdir / f"{name}.parquet")
        f.columns = [int(c) for c in f.columns]
        fc[name] = f
    d = sh.index.get_level_values("date")
    out = {}
    for name, ref in REFS.items():
        lo = "2021-01-01" if name == "GBM-from-2020" else "2020-01-01"
        actual = sh[(d >= lo) & (d <= cfg["sample"]["main_end"])]
        use = {m: fc[m][fc[m].index.isin(actual.index)] for m in dict.fromkeys(["RM", ref, name])}
        losses = RP.model_losses(actual, use, vw, dv)
        diff = L.daily_mean(losses[(name, "se")] - losses[(ref, "se")])
        res = {"r2_vs_rm": L.r2_vs(losses[("RM", "se")], losses[(name, "se")]),
               "ref": ref, "ref_r2_vs_rm": L.r2_vs(losses[("RM", "se")], losses[(ref, "se")]),
               "p_vs_ref": T.dm_test(diff.to_numpy())[1], "stock_days": int(len(losses)),
               "te_reduction_vs_rm": float(1 - losses[(name, "te_bp")].mean() / losses[("RM", "te_bp")].mean())}
        if name == "GBM-from-2020":
            days = losses.index.get_level_values("date")
            ex = losses.index[cal["expiry"].reindex(days).fillna(False).to_numpy(dtype=bool)]
            a = actual.loc[ex]
            for m in (name, ref):
                res[f"close_bias_pp_{m}"] = float(100 * (PL.align_to_actual(use[m], a).loc[ex, [23, 24]].sum(axis=1)
                                                         - a[[23, 24]].sum(axis=1)).mean())
            res["actual_close_share_pp"] = float(100 * a[[23, 24]].sum(axis=1).mean())
        out[name] = res
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
    (C.ROOT / "results" / "eval" / "variants.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
