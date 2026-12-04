"""Losses of several models on a common set of stock-days, and the tables built from them."""
from __future__ import annotations

import pandas as pd

import numpy as np

from ivp import pipeline as PL
from ivp.evaluate import losses as L
from ivp.evaluate import tests as T
from ivp.evaluate import vwap as V

METRICS = ["se", "ae", "slicing", "te_bp"]
MODELS = ["RM", "RM-cal", "RM-EW", "RM-pool", "BDF", "Linear", "GBM", "Lin+GBM", "LSTM"]


def load_inputs(panel: pd.DataFrame, forecast_dir, models: list[str] = MODELS):
    """Saved forecasts by model, and the panel's shares, bin VWAPs and day VWAPs in the wide layout."""
    from ivp import panel as P
    fc = {m: pd.read_parquet(forecast_dir / f"{m}.parquet") for m in models}
    for f in fc.values():
        f.columns = [int(c) for c in f.columns]
    dv = panel.groupby(["symbol", "date"])["day_vwap"].first()
    return fc, P.to_wide(panel), P.to_wide(panel, "vwap"), dv


def closing_share_by_year(panel: pd.DataFrame, cal: pd.DataFrame, bins: tuple = (23, 24)) -> pd.DataFrame:
    """Average share of a stock's day volume traded in `bins` (by default 15:00-15:30), by calendar year, on
    monthly expiry days and on other days of the main regime; with an `index_expiry` column in `cal`, the other days
    are also split into weekly index-expiry days and plain days."""
    p = panel[(panel["regime"] == "main") & panel["bin"].isin(bins)]
    per_day = p.groupby(["symbol", "date"])["share"].sum().reset_index()
    flag = cal["expiry"].reindex(per_day["date"]).fillna(False).to_numpy(dtype=bool)
    per_day["day"] = pd.Series(flag).map({True: "expiry", False: "ordinary"}).to_numpy()
    per_day["year"] = per_day["date"].dt.year
    out = per_day.groupby(["year", "day"])["share"].mean().unstack("day")
    if "index_expiry" not in cal.columns:
        return out.reindex(columns=["ordinary", "expiry"])
    weekly = cal["index_expiry"].reindex(per_day["date"]).fillna(False).to_numpy(dtype=bool)
    other = per_day[~flag].assign(kind=pd.Series(weekly[~flag]).map({True: "weekly", False: "plain"}).to_numpy())
    split = other.groupby(["year", "kind"])["share"].mean().unstack("kind")
    return out.join(split.reindex(columns=["plain", "weekly"])).reindex(columns=["ordinary", "plain", "weekly",
                                                                                 "expiry"])


def closing_share_around(panel: pd.DataFrame, cal: pd.DataFrame, date: str, n: int = 12,
                         bins: tuple = (23, 24)) -> dict:
    """Average share of day volume traded in `bins` on the `n` monthly expiry days before `date` and the `n` from
    `date` on (each expiry day: the average across stocks)."""
    p = panel[(panel["regime"] == "main") & panel["bin"].isin(bins)]
    per_day = p.groupby(["date", "symbol"])["share"].sum().groupby(level="date").mean()
    exp = sorted(d for d in cal.index[cal["expiry"]] if d in per_day.index)
    cut = pd.Timestamp(date)
    before = [d for d in exp if d < cut][-n:]
    after = [d for d in exp if d >= cut][:n]
    ordinary = per_day[~per_day.index.isin(exp)]
    o_before = ordinary[(ordinary.index >= before[0]) & (ordinary.index < cut)]
    o_after = ordinary[(ordinary.index >= cut) & (ordinary.index <= after[-1])]
    return {"before": float(per_day.loc[before].mean()), "after": float(per_day.loc[after].mean()),
            "ordinary_before": float(o_before.mean()), "ordinary_after": float(o_after.mean()),
            "before_dates": [f"{d:%Y-%m-%d}" for d in before], "after_dates": [f"{d:%Y-%m-%d}" for d in after]}


def _daily(losses: pd.DataFrame, model: str, metric: str) -> pd.Series:
    return L.daily_mean(losses[(model, metric)])


def accuracy_table(losses: pd.DataFrame, bench: str = "RM", other: str = "BDF", reps: int = 10000,
                   seed: int = 0) -> pd.DataFrame:
    """One row per model: mean losses over stock-days; R^2 of the squared error and the relative reduction in VWAP
    tracking error against `bench`; Diebold-Mariano tests on the daily cross-stock mean squared error against
    `bench` and `other` and on the tracking error against `bench`; membership of the 90% model confidence set on
    the daily mean squared error."""
    models = list(dict.fromkeys(losses.columns.get_level_values(0)))
    mcs = T.mcs_losses(pd.DataFrame({m: _daily(losses, m, "se") for m in models}), alpha=0.10, reps=reps, seed=seed)
    mcs_te = T.mcs_losses(pd.DataFrame({m: _daily(losses, m, "te_bp") for m in models}), alpha=0.10, reps=reps,
                          seed=seed)
    rows = {}
    for m in models:
        r = {k: float(losses[(m, k)].mean()) for k in METRICS}
        r["r2"] = L.r2_vs(losses[(bench, "se")], losses[(m, "se")])
        r["te_reduction"] = 1.0 - r["te_bp"] / float(losses[(bench, "te_bp")].mean())
        for ref, tag in ((bench, "rm"), (other, "bdf"), ("Linear", "linear"), ("GBM", "gbm")):
            if ref in models and m != ref:
                r[f"dm_stat_{tag}"], r[f"dm_p_{tag}"] = T.dm_test(_daily(losses, m, "se") - _daily(losses, ref, "se"))
            else:
                r[f"dm_stat_{tag}"], r[f"dm_p_{tag}"] = np.nan, np.nan
        r["dm_p_te_rm"] = (T.dm_test(_daily(losses, m, "te_bp") - _daily(losses, bench, "te_bp"))[1]
                           if m != bench else np.nan)
        r["in_mcs"] = m in mcs
        r["in_mcs_te"] = m in mcs_te
        rows[m] = r
    return pd.DataFrame.from_dict(rows, orient="index")


def per_stock_wins(losses: pd.DataFrame, bench: str = "RM", metric: str = "se", alpha: float = 0.05,
                   holm: bool = False) -> pd.Series:
    """Number of stocks for which a model's loss is significantly below the benchmark's: Diebold-Mariano test on the
    stock's own daily loss differential, one-sided at `alpha`; with `holm`, the one-sided p-values of the stocks are
    adjusted by Holm's step-down procedure before counting."""
    out = {}
    for m in dict.fromkeys(losses.columns.get_level_values(0)):
        if m == bench:
            out[m] = 0
            continue
        d = (losses[(m, metric)] - losses[(bench, metric)])
        one_sided = []
        for _, g in d.groupby(level="symbol"):
            stat, p = T.dm_test(g.to_numpy())
            one_sided.append(p / 2 if stat < 0 else 1 - p / 2)
        p1 = np.sort(np.asarray(one_sided))
        if holm:
            adj = np.maximum.accumulate(np.minimum(1.0, p1 * (len(p1) - np.arange(len(p1)))))
            out[m] = int((adj < alpha).sum())
        else:
            out[m] = int((p1 < alpha).sum())
    return pd.Series(out)


def model_losses(actual: pd.DataFrame, fcs: dict[str, pd.DataFrame], bin_vwap: pd.DataFrame,
                 day_vwap: pd.Series) -> pd.DataFrame:
    """Columns (model, metric) for metric in se, ae, slicing, te_bp, on the stock-days every model forecasts."""
    aligned = {m: PL.align_to_actual(f, actual) for m, f in fcs.items()}
    rows = actual.index
    for f in aligned.values():
        rows = rows.intersection(f.index[f.notna().any(axis=1)])
    rows = rows.sort_values()
    parts = {}
    for m, f in aligned.items():
        loss = L.share_losses(actual.loc[rows], f.loc[rows])
        loss["te_signed_bp"] = V.tracking_error_signed_bp(f.loc[rows], bin_vwap.loc[rows], day_vwap.loc[rows])
        loss["te_bp"] = loss["te_signed_bp"].abs()
        parts[m] = loss
    return pd.concat(parts, axis=1)


def gains_over(actual: pd.DataFrame, fcs: dict[str, pd.DataFrame], bench: str = "RM") -> pd.DataFrame:
    """Per model: mean squared error of the shares, gain (one minus the total squared error over the benchmark's)
    and number of stock-days, on the stock-days every model forecasts."""
    aligned = {m: PL.align_to_actual(f, actual) for m, f in fcs.items()}
    rows = actual.index
    for f in aligned.values():
        rows = rows.intersection(f.index[f.notna().any(axis=1)])
    se = {m: L.share_losses(actual.loc[rows], f.loc[rows])["se"] for m, f in aligned.items()}
    return pd.DataFrame({m: {"se": s.mean(), "r2": L.r2_vs(se[bench], s), "n": len(s)} for m, s in se.items()}).T


def gains_by_group(actual: pd.DataFrame, fcs: dict[str, pd.DataFrame], group_of: dict[str, str],
                   bench: str = "RM") -> pd.DataFrame:
    """`gains_over` within each group of stocks (index: group, model); stocks without a group are left out."""
    sym = actual.index.get_level_values("symbol").map(group_of)
    out = {g: gains_over(actual[sym == g], fcs, bench) for g in dict.fromkeys(group_of.values())}
    return pd.concat(out, names=["group", "model"])


def rank_groups(ranks: dict[str, int], parts: int) -> list[tuple[str, list[str]]]:
    """The stocks in `parts` groups of nearly equal size by rank (most traded first), labelled by rank range."""
    order = sorted(ranks, key=ranks.get)
    out = []
    for g in np.array_split(np.array(order, dtype=object), parts):
        r = [ranks[s] for s in g]
        out.append((f"Ranks {min(r)}--{max(r)}", list(g)))
    return out


def group_gains(losses: pd.DataFrame, stocks: list[str], models: list[str], bench: str = "RM") -> dict:
    """From saved per-stock-day losses: one minus each model's total squared error over the benchmark's, on the
    stock-days of `stocks`, with the number of stocks and stock-days."""
    sub = losses[losses.index.get_level_values("symbol").isin(stocks)]
    total = sub[(bench, "se")].sum()
    return {"stocks": len(stocks), "stock_days": int(len(sub)),
            **{m: float(1 - sub[(m, "se")].sum() / total) for m in models}}


def swap_close(base: pd.DataFrame, close_from: pd.DataFrame, bins: tuple = (23, 24)) -> pd.DataFrame:
    """A schedule with `close_from`'s shares in `bins` and `base`'s shares elsewhere, rescaled so the day sums to
    one (which part of a schedule's tracking error comes from its closing allocation)."""
    b, c = base.align(close_from, join="inner")
    cols = [k for k in bins if k in b.columns]
    rest = [k for k in b.columns if k not in cols]
    out = b.copy()
    out[cols] = c[cols]
    scale = (1.0 - c[cols].sum(axis=1)) / b[rest].sum(axis=1)
    out[rest] = b[rest].mul(scale, axis=0)
    return out
