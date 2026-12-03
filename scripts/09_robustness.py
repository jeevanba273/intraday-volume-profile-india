"""Robustness of Result 1 on the main test sample: the 20-day rolling mean as the benchmark, 30-minute bins (adjacent
15-minute shares summed), 2020 left out, the 25 most and the 25 least traded stocks of 2015 separately, and the
opening bin left out of the loss. Output: results/eval/robust.parquet (variant x model: mean squared error, R^2 of
the squared error against the variant's benchmark)."""
from __future__ import annotations

import json

import pandas as pd

from ivp import config as C
from ivp import pipeline as PL
from ivp.evaluate import losses as L
from ivp.evaluate import report as RP
from ivp.models import rolling as R


def score(actual: pd.DataFrame, fcs: dict, bench: str = "RM") -> pd.DataFrame:
    aligned = {m: PL.align_to_actual(f, actual) for m, f in fcs.items()}
    rows = actual.index
    for f in aligned.values():
        rows = rows.intersection(f.index[f.notna().any(axis=1)])
    se = {m: L.share_losses(actual.loc[rows], f.loc[rows])["se"] for m, f in aligned.items()}
    return pd.DataFrame({m: {"se": s.mean(), "r2": L.r2_vs(se[bench], s), "n": len(s)} for m, s in se.items()}).T


def pairs(w: pd.DataFrame) -> pd.DataFrame:
    """15-minute shares summed into 30-minute bins (the last bin of an odd count stays alone)."""
    return w.T.groupby(lambda c: c // 2).sum(min_count=1).T


def main() -> None:
    cfg = C.load_config()
    panel = pd.read_parquet(C.ROOT / "data" / "derived" / "panel.parquet")
    fc, sh, _, _ = RP.load_inputs(panel, C.ROOT / "results" / "forecasts")
    d = sh.index.get_level_values("date")
    actual = sh[(d >= "2020-01-01") & (d <= cfg["sample"]["main_end"])]
    fc = {m: f[f.index.isin(actual.index)] for m, f in fc.items()}
    ranks = json.loads((C.ROOT / "data" / "derived" / "universe.json").read_text())["ranks"]
    top = sorted(ranks, key=ranks.get)[:25]
    sym = actual.index.get_level_values("symbol")
    out = {"base": score(actual, fc)}
    rm20 = R.rolling_mean(sh, 20)  # the common 20-day curve, against the window chosen on 2018-2019
    out["rolling mean over 20 days"] = score(actual, {**fc, "RM": rm20[rm20.index.isin(actual.index)]})
    # stocks with single-stock futures in every month of the test period, from the derivatives bhavcopies: Yes Bank
    # (none from mid-2020 to late 2024), Tata Elxsi (2020 to late 2024), Suzlon (mid-2019 to mid-2025), Wockhardt
    # (none after mid-2019) and Sammaan Capital (most of 2024-2025, none after mid-2026) are left out
    gaps = ["YESBANK", "TATAELXSI", "SUZLON", "WOCKPHARMA", "SAMMAANCAP"]
    out["stocks with derivatives throughout"] = score(actual[~sym.isin(gaps)], fc)
    out["30-minute bins"] = score(pairs(actual), {m: pairs(PL.align_to_actual(f, actual)) for m, f in fc.items()})
    keep = actual.index.get_level_values("date").year != 2020
    out["2020 left out"] = score(actual[keep], fc)
    out["25 most traded"] = score(actual[sym.isin(top)], fc)
    out["25 least traded"] = score(actual[~sym.isin(top)], fc)
    no_open = actual.drop(columns=0)
    out["opening bin left out"] = score(no_open.div(no_open.sum(axis=1), axis=0),
                                        {m: f.drop(columns=0) for m, f in fc.items()})
    res = pd.concat(out, names=["variant", "model"])
    res.to_parquet(C.ROOT / "results" / "eval" / "robust.parquet")
    print(res.round(4).to_string())


if __name__ == "__main__":
    main()
