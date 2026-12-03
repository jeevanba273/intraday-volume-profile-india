"""LaTeX tables of the paper, built from the results files (booktabs, threeparttable notes)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

LABEL = {"RM": "Rolling mean (RM)", "RM-cal": "RM, expiry days apart", "RM-EW": "Exponential mean",
         "RM-pool": "Pooled mean", "BDF": "Component model (BDF)", "Linear": "Linear (ridge)", "GBM": "LightGBM",
         "Lin+GBM": "Linear + trees", "LSTM": "LSTM network", "LSTM-24": "LSTM network, 24 bins"}


def _missing(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x)) or (isinstance(x, (np.floating,)) and np.isnan(x))


def num(x, d: int = 2) -> str:
    if _missing(x):
        return ""
    s = f"{float(x):.{d}f}"
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]  # no minus sign on a value that rounds to zero
    return s.replace("-", "$-$", 1) if s.startswith("-") else s


def pct(x, d: int = 1) -> str:
    return "" if _missing(x) else num(100.0 * float(x), d)


def pval(p) -> str:
    if _missing(p):
        return ""
    return "$<$0.001" if p < 0.0005 else f"{p:.3f}"


def prel(p) -> str:
    """A p-value for the text, with its relation: $p<0.001$ or $p=0.041$."""
    if _missing(p):
        return ""
    return "$p<0.001$" if p < 0.0005 else f"$p={p:.3f}$"


def esc(s: str) -> str:
    return s.replace("&", r"\&").replace("%", r"\%")


def row(cells: list[str]) -> str:
    return " & ".join(cells) + r" \\"


def wrap(rows: list[str], header: str | None, colspec: str, caption: str, label: str, note: str,
         size: str = "small") -> str:
    """A booktabs table in a threeparttable; header None gives a table without a header row."""
    body = "\n".join(rows)
    head = "" if header is None else f"{header}\n" r"\midrule" "\n"
    return (r"\begin{table}[htbp]" "\n" r"\centering" "\n" r"\begin{threeparttable}" "\n"
            rf"\caption{{{caption}}}" "\n" rf"\label{{{label}}}" "\n" rf"\{size}" "\n"
            rf"\begin{{tabular}}{{{colspec}}}" "\n" r"\toprule" "\n" f"{head}"
            f"{body}\n" r"\bottomrule" "\n" r"\end{tabular}" "\n" r"\begin{tablenotes}[flushleft]" "\n"
            r"\footnotesize" "\n" rf"\item {note}" "\n" r"\end{tablenotes}" "\n" r"\end{threeparttable}" "\n"
            r"\end{table}" "\n")


def interval(ci) -> str:
    """A bootstrap interval of a proportion, in per cent: [2.1, 3.5]."""
    return "" if ci is None else f"[{pct(ci[0])}, {pct(ci[1])}]"


def accuracy(acc: pd.DataFrame, models: list[str], ci: dict | None = None) -> str:
    """Result 1: accuracy of the day-ahead share forecasts, with block-bootstrap intervals of the gain."""
    ci = ci or {}
    rows = [row([LABEL[m], num(acc.loc[m, "se"], 3), num(acc.loc[m, "ae"], 3), num(acc.loc[m, "slicing"], 4),
                 pct(acc.loc[m, "r2"]), interval(ci.get(m)), pval(acc.loc[m, "dm_p_rm"]),
                 pval(acc.loc[m].get("dm_p_linear", float("nan"))), "yes" if bool(acc.loc[m, "in_mcs"]) else "no"])
            for m in models]
    header = row(["Model", "MSE", "MAE", "Slicing", r"Gain (\%)", r"95\% interval", "$p$, RM", "$p$, Lin.", "MCS"])
    note = ("Day-ahead forecasts of each stock's share of the day's volume in each 15-minute bin, made after the "
            "close of the previous trading day. MSE and MAE: mean squared (in squared percentage points) and mean "
            "absolute (in percentage points) error of the bin shares, averaged over bins and stock-days. Slicing "
            "loss: minus the sum over bins of the actual share times the log of the forecast share (Brownlees, "
            "Cipollini and Gallo 2011). Gain: one minus the model's total squared error over the rolling mean's; "
            "95\\% interval: percentiles of a moving-block bootstrap over dates (blocks of 20 days, 2,000 draws). "
            "$p$: two-sided Diebold--Mariano $p$-values for the daily cross-stock mean squared error against the "
            "rolling mean (RM) and the linear model (Lin.), with Newey--West variance. MCS: in the 90\\% model "
            "confidence set of Hansen, Lunde and Nason (2011) on the same daily losses.")
    return wrap(rows, header, "lrrrrcrrc", "Accuracy of the volume-share forecasts", "tab:accuracy", note,
                size="footnotesize")


def vwap(acc: pd.DataFrame, models: list[str], dist: dict | None = None) -> str:
    """Result 2: tracking error of static VWAP schedules built from the forecasts."""
    dist = dist or {}
    rows = [row([LABEL[m], num(acc.loc[m, "te_bp"], 2), num(dist.get(m, {}).get("p50"), 2),
                 num(dist.get(m, {}).get("p90"), 2), num(acc.loc[m, "te_rms"], 2), pct(acc.loc[m, "te_reduction"]),
                 pval(acc.loc[m, "dm_p_te_rm"]), "yes" if bool(acc.loc[m].get("in_mcs_te", False)) else "no"])
            for m in models]
    header = row(["Model", "Mean", "Median", "90th pct.", "RMS", r"Reduction (\%)", "DM $p$, RM", "MCS"])
    note = ("A schedule set before the open trades the forecast share of an order in each 15-minute bin at that "
            "bin's volume-weighted average price (typical price of the one-minute bars weighted by volume); the "
            "tracking error is its absolute deviation from the day's VWAP, in basis points, for each stock-day. "
            "Mean, median, 90th percentile and root mean square (RMS) over stock-days. Reduction: one minus the mean "
            "tracking error over the rolling mean's. DM $p$: Diebold--Mariano test on the daily cross-stock mean "
            "tracking error against the rolling mean. MCS: in the 90\\% model confidence set on the daily mean "
            "tracking error. No price impact is modelled.")
    return wrap(rows, header, "lrrrrrrc", "Tracking error of VWAP schedules built from the forecasts", "tab:vwap",
                note, size="footnotesize")


DAY = {"expiry": "Expiry days", "ordinary": "Ordinary days"}
SHORT = {"RM": "RM", "RM-cal": "RM-cal", "RM-EW": "Exp.", "RM-pool": "Pooled", "BDF": "BDF", "Linear": "Linear", "GBM": "LightGBM", "Lin+GBM": "Lin.+trees", "LSTM": "LSTM"}


def _panel(title: str, ncol: int) -> str:
    return rf"\multicolumn{{{ncol}}}{{l}}{{\textit{{{title}}}}} \\"


def day_type(by: pd.DataFrame, models: list[str]) -> str:
    """Accuracy and tracking error on monthly expiry days and on other days."""
    rows = []
    for d in ("ordinary", "expiry"):
        g = by.xs(d, level="day")
        rows.append(_panel(f"{DAY[d]} ({int(g['n'].iloc[0]):,} stock-days)".replace(",", "{,}"), 6))
        for m in models:
            r = g.loc[m]
            rows.append(row([LABEL[m], num(r["se"], 3), pct(r["r2"]), pval(r["dm_p_se"]), num(r["te_bp"], 2),
                             pval(r["dm_p_te"])]))
    header = row(["Model", "MSE", r"Gain (\%)", "$p$", "Tracking error (bp)", "$p$"])
    note = ("Main test sample, split by whether the day is a monthly expiry day of the stock derivatives. MSE and "
            r"gain as in Table~\ref{tab:accuracy}; tracking error as in Table~\ref{tab:vwap}. $p$: tests against "
            "the rolling mean on the daily cross-stock mean loss, Diebold--Mariano on ordinary days and paired "
            "$t$-tests on the expiry days, which are a month apart.")
    return wrap(rows, header, "lrrrrr", "Ordinary and expiry days", "tab:daytype", note)


def closing_share(cs: pd.DataFrame) -> str:
    """Share of a stock's day volume traded from 15:00 to 15:30, by year and type of day."""
    if "plain" in cs.columns:
        rows = [row([str(y), pct(cs.loc[y, "plain"]), pct(cs.loc[y, "weekly"]), pct(cs.loc[y, "expiry"])])
                for y in cs.index]
        header = row(["Year", r"Plain days (\%)", r"Weekly index expiry (\%)", r"Monthly expiry (\%)"])
        colspec = "lrrr"
    else:
        rows = [row([str(y), pct(cs.loc[y, "ordinary"]), pct(cs.loc[y, "expiry"])]) for y in cs.index]
        header = row(["Year", r"Ordinary days (\%)", r"Expiry days (\%)"])
        colspec = "lrr"
    note = ("Average over stock-days of the share of the day's volume traded in the last two 15-minute bins "
            "(15:00 to 15:30), whose trades set the official closing price, on monthly expiry days of the stock "
            "derivatives, on the other expiry days of the weekly NIFTY and BANKNIFTY options, and on plain days; "
            "2026 to July.")
    return wrap(rows, header, colspec, "Volume in the closing half hour", "tab:closing", note)


SETTLEMENT = {"did": "Stocks moved against stocks not yet moved",
              "did_stacked": "Each batch against the last batch only",
              "did_2017_on": "Expiry days from January 2017, not 2018",
              "did_level": "Expiry-day share, not differenced",
              "placebo": "Placebo: false move six months earlier"}


def settlement(res: dict) -> str:
    """Physical settlement and the expiry-day closing rush: fixed-effects estimates, in percentage points."""
    rows = []
    for k, label in SETTLEMENT.items():
        r = res[k]
        rows.append(row([label, num(100 * r["beta"], 2), num(100 * r["se_stock"], 2), pval(r["p_stock"]),
                         pval(r["p_twoway"]), f"{int(r['n']):,}".replace(",", "{,}")]))
    header = row(["Comparison", "Estimate (pp)", "s.e.", "$p$, stock", "$p$, two-way", "Stock-days"])
    note = ("Outcome: a stock's share of the day's volume traded from 15:00 to 15:30 on a monthly expiry day minus "
            "its average share in 15:00 to 15:30 over its previous 15 other kept days (last row: the expiry-day "
            "share itself), regressed on an indicator that the stock's derivatives were settled by delivery at that "
            "expiry, with stock and expiry-day fixed effects; expiry days from January 2018 to September 2019 "
            "(before the last batch moved) unless stated. Second row: one data set per batch (July 2018, April and "
            "July 2019) with the stocks of the October 2019 batch as controls, fixed effects by data set "
            "(Cengiz et al. 2019). Placebo: each stock of the early batches given a false move six months before its real "
            "one, its days from the real move dropped. Standard errors (s.e.) clustered by stock, $p$ from the "
            "$t$-distribution; two-way: by stock and expiry day.")
    return wrap(rows, header, "lrrrrr", "Physical settlement and the expiry-day closing rush", "tab:settlement",
                note, size="footnotesize")


VARIANTS = [("All inputs", "Linear", "GBM-1seed"), ("Without the market profile", "Linear-no-market", "GBM-no-market"),
            ("Without volume and return", "Linear-no-volume", "GBM-no-volume"),
            ("Without the calendar", "Linear-no-calendar", "GBM-no-calendar"),
            ("Without the stock's identity", "Linear-no-stock", "GBM-no-stock"),
            ("One model per stock", "Linear-by-stock", "GBM-by-stock")]


def variants(v: dict) -> str:
    """Where the gains come from: gains of linear and tree variants against the rolling mean, and tests against
    the model with all inputs."""
    rows = []
    for label, lin, gbm in VARIANTS:
        if lin == "Linear":
            ref = next(x for x in v.values() if "ref_r2_vs_rm" in x and x.get("ref") in (None, "Linear"))
            cells = [pct(ref["ref_r2_vs_rm"]), ""]
        else:
            cells = [pct(v[lin]["r2_vs_rm"]), pval(v[lin]["p_vs_ref"])] if lin in v else ["", ""]
        g = v.get(gbm, {})
        cells += [pct(g.get("r2_vs_rm")), "" if gbm == "GBM-1seed" else pval(g.get("p_vs_ref"))]
        rows.append(row([label] + cells))
    header = row(["Inputs and pooling", r"Linear (\%)", "$p$", r"LightGBM (\%)", "$p$"])
    note = ("Gain in mean squared error against the rolling mean on the main test sample, each variant on the "
            "stock-days it, its reference and the rolling mean all forecast. LightGBM variants use one seed, and are "
            "compared with LightGBM with all inputs and one seed; linear variants with the linear model with all "
            "inputs. $p$: Diebold--Mariano test against that reference. Market profile: the cross-stock averages of "
            "the one-day lag and the 20-day mean; volume and return: the previous day's relative log volume and "
            "absolute return.")
    return wrap(rows, header, "lrrrr", "Where the gains come from", "tab:variants", note)


def auction(acc: pd.DataFrame, models: list[str], days: int, stock_days: int, last_day: str) -> str:
    """Forecasts of the 24-bin continuous-session profile after the closing auction began, models not refitted."""
    rows = [row([LABEL[m], num(acc.loc[m, "se"], 3), pct(acc.loc[m, "r2"]), pval(acc.loc[m, "dm_p_rm"]),
                 num(acc.loc[m, "te_bp"], 2), pct(acc.loc[m, "te_reduction"]), pval(acc.loc[m, "dm_p_te_rm"])])
            for m in models]
    header = row(["Model", "MSE", r"Gain (\%)", "DM $p$", "Tracking error (bp)", r"Reduction (\%)", "DM $p$"])
    sd = f"{stock_days:,}".replace(",", "{,}")
    note = (f"3 August to {last_day} ({days} trading days, {sd} stock-days), when continuous "
            "trading in the sample stocks ended at 15:15 and the closing price was set in a separate auction. "
            "Forecasts of the share of continuous-session volume in each of the 24 bins from 09:15 to 15:15, from "
            "models fitted to data up to December 2025 and not refitted; the 25-bin forecasts lose their last bin "
            "and are rescaled to one. Measures and tests as in Tables~\\ref{tab:accuracy} and~\\ref{tab:vwap}, "
            "against the rolling mean.")
    return wrap(rows, header, "lrrrrrr", "Forecasts after the closing auction began", "tab:auction", note,
                size="footnotesize")


def by_year(by: pd.DataFrame, models: list[str]) -> str:
    """The rolling mean's own error and each model's gain against it by test year, with the Diebold-Mariano p-value
    of LightGBM against the rolling mean and against the linear model."""
    rows = []
    for y in sorted(by.index.get_level_values("year").unique()):
        g = by.xs(y, level="year")
        cells = [str(y), num(g["rm_se"].iloc[0], 2)] + [pct(g.loc[m, "r2"]) for m in models]
        cells += [pval(g.loc["GBM", "dm_p_se"]), pval(g.loc["GBM", "dm_p_lin"])]
        rows.append(row(cells))
    header = row(["Year", "RM MSE"] + [SHORT[m] for m in models] + [r"$p$, RM", r"$p$, Lin."])
    note = (r"RM MSE: mean squared error of the rolling mean's shares (squared percentage points). Gain (\%): one "
            r"minus each model's total squared error of the bin shares over that of the rolling mean, by test year "
            r"(2026 to July). $p$: two-sided Diebold--Mariano $p$-values of LightGBM against the rolling mean (RM) and "
            r"the linear model (Lin.) on the daily cross-stock mean squared error.")
    return wrap(rows, header, "lr" + "r" * (len(models) + 2), "Accuracy by year", "tab:byyear", note)


def _month(x: str) -> str:
    """'2019-07' -> 'Jul 2019'; other text unchanged."""
    try:
        return pd.Timestamp(f"{x}-01").strftime("%b %Y") if len(x) == 7 and x[4] == "-" else x
    except ValueError:
        return x


def stocks(ranks: dict[str, int], phases: dict[str, str], gaps: dict[str, str], columns: int = 2) -> str:
    """The sample stocks by 2015 traded-value rank, with the first physically settled expiry of their derivatives
    and any period without single-stock futures in the test years; `columns` groups side by side."""
    order = sorted(ranks, key=ranks.get)
    cells = [[str(ranks[s]), esc(s), _month(phases.get(s, "")), esc(gaps.get(s, ""))] for s in order]
    per = -(-len(cells) // columns)
    rows = []
    for i in range(per):
        line = []
        for c in range(columns):
            j = c * per + i
            line += cells[j] if j < len(cells) else ["", "", "", ""]
        rows.append(row(line))
    header = row(["Rank", "Symbol", "Physical", "No futures"] * columns)
    note = ("Rank: by traded value in 2015 among NSE stocks (ranks of stocks without one-minute bars are skipped). "
            "Physical: first monthly expiry settled by delivery (NSE circulars NSE/FAOP/37594 and NSE/FAOP/39873; "
            "Suzlon was settled by delivery before January 2019, first expiry not found). No futures: test years with "
            "months without single-stock futures (all: none in the test period), from NSE's derivatives bhavcopies.")
    return wrap(rows, header, "rllr" * columns, "The sample stocks", "tab:stocks", note, size="scriptsize")


ROBUST = {"base": "Main sample", "rolling mean over 20 days": "Benchmark: rolling mean over 20 days",
          "stocks with derivatives throughout": "Stocks with derivatives throughout",
          "30-minute bins": "30-minute bins", "2020 left out": "2020 left out",
          "25 most traded": "25 most traded stocks of 2015", "25 least traded": "25 least traded stocks of 2015",
          "opening bin left out": "Opening bin left out of the loss"}


def robust(r: pd.DataFrame, models: list[str]) -> str:
    """Gain against the rolling mean under alternative choices."""
    variants = [v for v in ROBUST if v in r.index.get_level_values("variant")]
    rows = [row([ROBUST[v]] + [pct(r.loc[(v, m), "r2"]) for m in models]) for v in variants]
    header = row(["Variant"] + [SHORT[m] for m in models])
    note = (r"Gain (\%): one minus each model's total squared error of the bin shares over that of the rolling "
            "mean (the 20-day rolling mean in the second row), on the main test sample unless stated.")
    return wrap(rows, header, "l" + "r" * len(models), "Robustness of the accuracy ranking", "tab:robust", note)
