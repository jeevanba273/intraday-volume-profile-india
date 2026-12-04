"""Collect the mid- and small-cap check (docs/midcap_protocol.md): the stocks ranked 56-155 by 2015 traded value, run
with the unchanged pipeline and frozen settings in a separate checkout (IVP_CONFIG=configs/midcap.yaml, stages 01,
03, 06 and 07). Copies that run's accuracy table and bootstrap intervals, and computes the gains by group of stocks
from the main sample's 25 most traded to the least traded tercile of the check.

Outputs: results/eval/midcap.json, results/eval/midcap_accuracy.parquet, results/eval/gradient.parquet.
Usage: python scripts/13_midcap.py [mid-cap checkout, default ../midcap-run]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from ivp import config as C
from ivp.evaluate import report as RP

GRADIENT_MODELS = ["RM-EW", "BDF", "Linear", "GBM", "LSTM"]


def main() -> None:
    mid = Path(sys.argv[1]) if len(sys.argv) > 1 else C.ROOT.parent / "midcap-run"
    ev, out = mid / "results" / "eval", C.ROOT / "results" / "eval"
    acc = pd.read_parquet(ev / "accuracy.parquet")
    acc.to_parquet(out / "midcap_accuracy.parquet")
    boot = json.loads((ev / "bootstrap.json").read_text())
    (out / "midcap_bootstrap.json").write_text(json.dumps(boot, indent=1) + "\n")
    per_stock = json.loads((ev / "per_stock.json").read_text())
    summary = json.loads((mid / "results" / "data_summary.json").read_text())
    universe = json.loads((mid / "data" / "derived" / "universe.json").read_text())
    losses = pd.read_parquet(ev / "losses_main.parquet")

    main_ranks = json.loads((C.ROOT / "data" / "derived" / "universe.json").read_text())["ranks"]
    main_losses = pd.read_parquet(out / "losses_main.parquet")
    rows = [{"group": g, **RP.group_gains(main_losses, s, GRADIENT_MODELS)} for g, s in RP.rank_groups(main_ranks, 2)]
    rows += [{"group": g, **RP.group_gains(losses, s, GRADIENT_MODELS)} for g, s in RP.rank_groups(universe["ranks"], 3)]
    grad = pd.DataFrame(rows)
    grad.to_parquet(out / "gradient.parquet")

    res = {"stocks": len(universe["symbols"]), "rank_from": min(universe["ranks"].values()),
           "rank_to": max(universe["ranks"].values()), "skipped_no_minute_data": len(universe["skipped"]),
           "stock_days_kept_main": int(summary["kept_by_regime"]["main"]),
           "stock_days_dropped": int(summary["stock_days_dropped"]),
           "test_stock_days": int(len(losses)),
           "ci": {k.split("|")[0]: v["ci"] for k, v in boot.items() if isinstance(v, dict) and k.endswith("|se")},
           "wins_vs_rm_se_holm": per_stock.get("wins_vs_rm_se_holm"),
           "gradient": grad.to_dict("records")}
    (out / "midcap.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "gradient"}, indent=1, default=float))
    print(grad.round(4).to_string())


if __name__ == "__main__":
    main()
