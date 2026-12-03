"""The expiry-day closing rush and the move of stock derivatives to physical settlement, stock by stock: the batches
moved in July 2018, April, July and October 2019, so stocks that had moved can be compared with stocks that had not
yet moved on the same expiry days (stock and expiry-day fixed effects)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def first_physical(path) -> dict[str, pd.Timestamp]:
    """Symbol -> first day of the month of its first physically settled expiry."""
    t = pd.read_csv(path, comment="#")
    return {r.symbol: pd.Timestamp(f"{r.first_physical_expiry}-01") for r in t.itertuples()}


def excess_closing_share(panel: pd.DataFrame, cal: pd.DataFrame, bins: tuple = (23, 24),
                         pre_days: int = 15) -> pd.DataFrame:
    """Per stock and monthly expiry day: the share of the day's volume traded in `bins` (close_expiry), the stock's
    mean share in `bins` over its previous `pre_days` kept days that were not monthly expiry days (close_other), and
    y = close_expiry - close_other."""
    p = panel[(panel["regime"] == "main") & panel["bin"].isin(bins)]
    close = p.groupby(["symbol", "date"])["share"].sum()
    is_exp = cal["expiry"].reindex(close.index.get_level_values("date")).fillna(False).to_numpy(dtype=bool)
    rows = []
    for s, g in close.groupby(level="symbol"):
        g = g.droplevel("symbol")
        e = is_exp[close.index.get_level_values("symbol") == s]
        other = g[~e]
        for d in g.index[e]:
            prev = other[other.index < d].tail(pre_days)
            if len(prev) < pre_days:
                continue
            rows.append({"symbol": s, "date": d, "close_expiry": float(g[d]), "close_other": float(prev.mean())})
    out = pd.DataFrame(rows)
    out["y"] = out["close_expiry"] - out["close_other"]
    return out


def _fe_ols(d: pd.DataFrame, unit: str, time: str, block: str | None = None) -> dict:
    """OLS of y on `treated` with `unit` and `time` fixed effects; standard errors clustered by `symbol`, and by
    `symbol` and `date` (two-way). With `block` (stacked data sets), one time dummy per block is dropped, since each
    block's unit and time dummies both sum to the block's indicator."""
    X = pd.get_dummies(d[[unit]].astype(str), drop_first=True, dtype=float)
    T = pd.get_dummies(d[time].astype(str), prefix="t", dtype=float)
    if block is None:
        T = T.iloc[:, 1:]
    else:
        firsts = d.groupby(block)[time].min().astype(str)
        T = T.drop(columns=[f"t_{x}" for x in firsts])
    X = X.join(T)
    X.insert(0, "treated", d["treated"].to_numpy())
    X = sm.add_constant(X)
    model = sm.OLS(d["y"].to_numpy(), X.to_numpy())
    g_stock = pd.factorize(d["symbol"])[0]
    g_date = pd.factorize(d["date"])[0]
    # t-distribution with clusters - 1 degrees of freedom (49 stocks, 21 to 33 expiry days)
    one = model.fit(cov_type="cluster", cov_kwds={"groups": g_stock}, use_t=True)
    two = model.fit(cov_type="cluster", cov_kwds={"groups": np.c_[g_stock, g_date]}, use_t=True)
    return {"beta": float(one.params[1]), "se_stock": float(one.bse[1]), "p_stock": float(one.pvalues[1]),
            "se_twoway": float(two.bse[1]), "p_twoway": float(two.pvalues[1]), "n": int(len(d))}


def did(df: pd.DataFrame, first: dict[str, pd.Timestamp]) -> dict:
    """OLS of y on an indicator of physical settlement at that expiry, with stock and expiry-day fixed effects;
    standard errors clustered by stock, and by stock and expiry day (two-way). Stocks without a date are left out."""
    d = df[df["symbol"].isin(first)].copy()
    d["treated"] = [float(t >= first[s]) for s, t in zip(d["symbol"], d["date"])]
    res = _fe_ols(d, "symbol", "date")
    ever = d.groupby("symbol")["treated"].max()
    return {**res, "stocks": int(d["symbol"].nunique()), "treated_stocks": int((ever > 0).sum()),
            "dates": int(d["date"].nunique())}


def did_stacked(df: pd.DataFrame, first: dict[str, pd.Timestamp], control_from: pd.Timestamp) -> dict:
    """Stacked comparison (Cengiz et al. 2019): one data set per batch moving before `control_from`, holding that
    batch and the stocks moving at or after `control_from` (not yet moved on any date of `df`), with fixed effects
    by stock and by expiry day within each data set; so a stock that moved earlier never serves as a control.
    Standard errors clustered by stock (and two-way by stock and expiry day)."""
    d = df[df["symbol"].isin(first)].copy()
    d["first"] = d["symbol"].map(first)
    controls = d[d["first"] >= control_from]
    stacks = []
    for c, g in d[d["first"] < control_from].groupby("first"):
        s = pd.concat([g, controls]).assign(stack=str(c.date()))
        stacks.append(s)
    st = pd.concat(stacks, ignore_index=True)
    st["treated"] = (st["date"] >= st["first"]).astype(float)
    st["unit"] = st["stack"] + "|" + st["symbol"]
    st["time"] = st["stack"] + "|" + st["date"].astype(str)
    res = _fe_ols(st, "unit", "time", block="stack")
    return {**res, "cohorts": len(stacks), "control_stocks": int(controls["symbol"].nunique()),
            "treated_stocks": int(d.loc[d["first"] < control_from, "symbol"].nunique())}


def event_time(df: pd.DataFrame, first: dict[str, pd.Timestamp], control_from: pd.Timestamp,
               window: range = range(-6, 6)) -> pd.Series:
    """Mean y of the stocks that moved before `control_from`, minus the mean y of the stocks moving at or after it
    on the same expiry day, by months relative to each treated stock's first physical expiry."""
    d = df[df["symbol"].isin(first)].copy()
    d["first"] = d["symbol"].map(first)
    ctrl = d[d["first"] >= control_from].groupby("date")["y"].mean()
    tr = d[d["first"] < control_from].copy()
    tr = tr[tr["date"] < control_from]
    tr["rel"] = (tr["date"].dt.year - tr["first"].dt.year) * 12 + (tr["date"].dt.month - tr["first"].dt.month)
    tr["gap"] = tr["y"] - tr["date"].map(ctrl)
    return tr[tr["rel"].isin(list(window))].groupby("rel")["gap"].mean()


def placebo(df: pd.DataFrame, first: dict[str, pd.Timestamp], months: int, control_from: pd.Timestamp) -> dict:
    """A test of the comparison's premise: each stock moving before `control_from` is given a false move `months`
    earlier and its days from the real move on are dropped, so any 'effect' reflects differences between the groups
    before the move. Same fixed effects and clustering as `did`."""
    d = df[df["symbol"].isin(first)].copy()
    real = d["symbol"].map(first)
    early = real < control_from
    d = d[~(early & (d["date"] >= real))]
    fake = d["symbol"].map(first) - pd.DateOffset(months=months)
    d["treated"] = ((d["symbol"].map(first) < control_from) & (d["date"] >= fake)).astype(float)
    return _fe_ols(d, "symbol", "date")
