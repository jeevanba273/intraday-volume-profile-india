"""Results 1 and 2 on the main test sample (January 2020 to July 2026, continuous trading to 15:30): losses of every
model on the common stock-days, the accuracy table with tests and the model confidence sets (squared error and
tracking error), the VWAP tracking error and its distribution, block-bootstrap intervals, the breakdowns by year,
by day type and by bin, where the expiry-day tracking gain comes from, and the closing half hour by year and around
October 2019. Outputs in results/eval/."""
from __future__ import annotations

import json

import pandas as pd
from scipy import stats

from ivp import config as C
from ivp import pipeline as PL
from ivp.evaluate import losses as L
from ivp.evaluate import report as RP
from ivp.evaluate import tests as T
from ivp.evaluate import vwap as V

MODELS = RP.MODELS
EVAL = C.ROOT / "results" / "eval"
BLOCK, REPS = 20, 2000


def reduction(model: str, bench: str = "RM", metric: str = "se"):
    return lambda d: 1.0 - d[(model, metric)].sum() / d[(bench, metric)].sum()


def gap(a: str, b: str, bench: str = "RM", metric: str = "se"):
    """Reduction of `a` minus reduction of `b`, both against `bench`."""
    return lambda d: (d[(b, metric)].sum() - d[(a, metric)].sum()) / d[(bench, metric)].sum()


def main() -> None:
    cfg = C.load_config()
    panel = pd.read_parquet(C.ROOT / "data" / "derived" / "panel.parquet")
    cal = pd.read_parquet(C.ROOT / "data" / "derived" / "calendar.parquet")
    fc, sh, vw, dv = RP.load_inputs(panel, C.ROOT / "results" / "forecasts")
    d = sh.index.get_level_values("date")
    actual = sh[(d >= "2020-01-01") & (d <= cfg["sample"]["main_end"])]
    losses = RP.model_losses(actual, {m: f[f.index.isin(actual.index)] for m, f in fc.items()}, vw, dv)
    EVAL.mkdir(parents=True, exist_ok=True)
    losses.to_parquet(EVAL / "losses_main.parquet")
    acc = RP.accuracy_table(losses)
    acc["te_rms"] = [float((losses[(m, "te_bp")] ** 2).mean() ** 0.5) for m in acc.index]
    acc.to_parquet(EVAL / "accuracy.parquet")

    # tracking error: distribution, sign, and how often a schedule beats the rolling mean's
    te = {}
    for m in MODELS:
        x = losses[(m, "te_bp")]
        te[m] = {"mean": float(x.mean()), "rms": float((x ** 2).mean() ** 0.5),
                 "p50": float(x.quantile(0.5)), "p90": float(x.quantile(0.9)), "p99": float(x.quantile(0.99)),
                 "mean_signed": float(losses[(m, "te_signed_bp")].mean()),
                 "share_better_than_rm": float((x < losses[("RM", "te_bp")]).mean()),
                 "share_over_100bp": float((x > 100).mean())}
    (EVAL / "te_distribution.json").write_text(json.dumps(te, indent=1) + "\n")

    # date-block bootstrap: reductions against the rolling mean, and gaps between the learners
    daily = losses.groupby(level="date").sum()
    boot = {"block": BLOCK, "reps": REPS, "dates": int(len(daily))}
    for m in MODELS:
        if m == "RM":
            continue
        for metric in ("se", "te_bp"):
            draws = T.block_bootstrap(daily, reduction(m, metric=metric), BLOCK, REPS, seed=1)
            boot[f"{m}|{metric}"] = {"estimate": reduction(m, metric=metric)(daily), "ci": T.interval(draws)}
    for a, b in (("GBM", "Linear"), ("Lin+GBM", "Linear"), ("LSTM", "Linear"), ("GBM", "LSTM"),
                 ("GBM", "RM-pool"), ("GBM", "RM-EW")):
        draws = T.block_bootstrap(daily, gap(a, b), BLOCK, REPS, seed=2)
        boot[f"{a}-{b}|se"] = {"estimate": gap(a, b)(daily), "ci": T.interval(draws)}
    (EVAL / "bootstrap.json").write_text(json.dumps(boot, indent=1) + "\n")

    def summary(rows) -> pd.DataFrame:
        sub = losses[rows]

        def dm_p(m: str, metric: str, ref: str = "RM") -> float:
            if m == ref:
                return float("nan")
            return T.dm_test(L.daily_mean(sub[(m, metric)] - sub[(ref, metric)]).to_numpy())[1]

        return pd.DataFrame({m: {"se": sub[(m, "se")].mean(), "te_bp": sub[(m, "te_bp")].mean(),
                                 "rm_se": sub[("RM", "se")].mean(),
                                 "r2": L.r2_vs(sub[("RM", "se")], sub[(m, "se")]), "dm_p_se": dm_p(m, "se"),
                                 "dm_p_te": dm_p(m, "te_bp"), "dm_p_lin": dm_p(m, "se", "Linear"),
                                 "te_reduction": 1 - sub[(m, "te_bp")].mean() / sub[("RM", "te_bp")].mean(),
                                 "n": len(sub)} for m in MODELS}).T

    days = losses.index.get_level_values("date")
    by_year = pd.concat({y: summary(days.year == y) for y in sorted(set(days.year))}, names=["year", "model"])
    by_year.to_parquet(EVAL / "by_year.parquet")
    first2 = days.year <= 2021
    gate = {"gbm_vs_rm_2020_2021": L.r2_vs(losses.loc[first2, ("RM", "se")], losses.loc[first2, ("GBM", "se")])}
    flag = cal["expiry"].reindex(days).fillna(False).to_numpy(dtype=bool)
    by_type = pd.concat({"expiry": summary(flag), "ordinary": summary(~flag)}, names=["day", "model"])
    by_type.to_parquet(EVAL / "by_day_type.parquet")
    # on the expiry days the dates are a month apart: paired tests on the daily means without autocorrelation terms
    ex = losses[flag]
    paired = {}
    for m in MODELS:
        if m != "RM":
            for metric in ("se", "te_bp"):
                x = L.daily_mean(ex[(m, metric)] - ex[("RM", metric)]).to_numpy()
                paired[f"{m}|{metric}"] = float(stats.ttest_1samp(x, 0.0).pvalue)

    a_days = actual.index.get_level_values("date")
    a_flag = cal["expiry"].reindex(a_days).fillna(False).to_numpy(dtype=bool)
    prof = {"Ordinary days": actual[~a_flag].mean().round(5).tolist(),
            "Expiry days": actual[a_flag].mean().round(5).tolist()}
    (EVAL / "profiles.json").write_text(json.dumps({"day_type": prof, "expiry_days": int(a_flag.sum()),
                                                    "expiry_dates": int(pd.Index(a_days[a_flag]).nunique()),
                                                    "ordinary_days": int((~a_flag).sum())}, indent=1) + "\n")
    a = actual.loc[losses.index]
    ex_rows = losses.index[flag]
    aligned = {m: PL.align_to_actual(fc[m], a).loc[losses.index] for m in MODELS}
    bias = {m: float(100 * (aligned[m].loc[ex_rows, [23, 24]].sum(axis=1)
                            - a.loc[ex_rows, [23, 24]].sum(axis=1)).mean()) for m in MODELS}
    # where the expiry-day tracking gain comes from: the closing half hour of one schedule, the rest of another
    te_ex = {m: float(losses.loc[ex_rows, (m, "te_bp")].mean()) for m in ("RM", "RM-cal", "GBM", "LSTM")}
    for close_from in ("GBM", "RM-cal", "Actual"):
        src = a if close_from == "Actual" else aligned[close_from]
        h = RP.swap_close(aligned["RM"].loc[ex_rows], src.loc[ex_rows])
        te_ex[f"RM with {close_from} close"] = float(V.tracking_error_bp(h, vw.loc[ex_rows], dv.loc[ex_rows]).mean())
    h = RP.swap_close(aligned["GBM"].loc[ex_rows], aligned["RM"].loc[ex_rows])
    te_ex["GBM with RM close"] = float(V.tracking_error_bp(h, vw.loc[ex_rows], dv.loc[ex_rows]).mean())
    (EVAL / "expiry_close_bias.json").write_text(json.dumps(
        {"pp_forecast_minus_actual_15_00_15_30": bias,
         "actual_share_15_00_15_30": float(100 * a.loc[ex_rows, [23, 24]].sum(axis=1).mean()),
         "te_bp_expiry_days": te_ex, "paired_t_p_expiry_days": paired}, indent=1) + "\n")
    by_bin = pd.DataFrame({m: ((aligned[m] - a) * 100).pow(2).mean() for m in MODELS})
    by_bin.to_parquet(EVAL / "by_bin.parquet")
    lin = fc["Linear"].loc[losses.index]
    misc = {**gate, "linear_days_with_a_zero_bin": float((lin <= 0).any(axis=1).mean()),
            "linear_days_te_over_100bp": float((losses[("Linear", "te_bp")] > 100).mean()),
            "rm_days_te_over_100bp": float((losses[("RM", "te_bp")] > 100).mean())}
    (EVAL / "misc.json").write_text(json.dumps(misc, indent=1) + "\n")
    RP.closing_share_by_year(panel, cal).to_parquet(EVAL / "closing_share.parquet")
    # all remaining stock derivatives moved to physical settlement from the October 2019 expiry
    (EVAL / "closing_share_oct2019.json").write_text(
        json.dumps(RP.closing_share_around(panel, cal, "2019-10-01", n=12), indent=1) + "\n")
    wins = RP.per_stock_wins(losses, "RM", "se")
    holm = RP.per_stock_wins(losses, "RM", "se", holm=True)
    vs_lin = RP.per_stock_wins(losses, "Linear", "se", holm=True)
    per_stock_gain = {m: (1 - losses[(m, "se")].groupby(level="symbol").sum()
                          / losses[("RM", "se")].groupby(level="symbol").sum()).describe().to_dict() for m in MODELS}
    (EVAL / "per_stock.json").write_text(json.dumps({"stocks": int(losses.index.get_level_values("symbol").nunique()),
                                                     "wins_vs_rm_se": wins.to_dict(),
                                                     "wins_vs_rm_se_holm": holm.to_dict(),
                                                     "wins_vs_linear_se_holm": vs_lin.to_dict(),
                                                     "gain_by_stock": per_stock_gain}, indent=1) + "\n")
    print(acc.round(4).to_string())
    print(json.dumps({k: v for k, v in boot.items() if "|se" in k}, indent=1))
    print(by_type.round(4).to_string())
    print(json.dumps(te_ex, indent=1), json.dumps(misc, indent=1))


if __name__ == "__main__":
    main()
