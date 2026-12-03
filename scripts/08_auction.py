"""The closing-auction period (3 August to 4 December 2026; continuous trading ends at 15:15): losses of every model,
fitted before the change and not retrained, on the 24-bin profile; losses week by week from the change; the average
profile before and after; and the auction's share of the day's volume (minute bars against the exchange totals,
from stage 03). Outputs: results/eval/auction.parquet, results/eval/auction_weekly.parquet,
results/eval/auction.json."""
from __future__ import annotations

import json

import pandas as pd

from ivp import config as C
from ivp import panel as P
from ivp.data import cas as CAS
from ivp.evaluate import report as RP
from ivp.evaluate import tests as T


def main() -> None:
    cfg = C.load_config()
    panel = pd.read_parquet(C.ROOT / "data" / "derived" / "panel.parquet")
    fc, sh, vw, dv = RP.load_inputs(panel, C.ROOT / "results" / "forecasts", RP.MODELS + ["LSTM-24"])
    out_dir = C.ROOT / "results" / "eval"
    d = sh.index.get_level_values("date")
    start, end = pd.Timestamp(cfg["sample"]["auction_start"]), pd.Timestamp(cfg["sample"]["auction_end"])
    auction_days = panel.loc[panel["regime"] == "auction", ["symbol", "date"]].drop_duplicates()
    under = pd.MultiIndex.from_frame(auction_days)
    actual = sh[(d >= start) & (d <= end) & sh.index.isin(under)]  # stocks under the closing auction only
    losses = RP.model_losses(actual, {m: f[f.index.isin(actual.index)] for m, f in fc.items()}, vw, dv)
    acc = RP.accuracy_table(losses, reps=5000)
    acc.to_parquet(out_dir / "auction.parquet")
    week = (losses.index.get_level_values("date") - start).days // 7
    weekly = pd.DataFrame({m: losses[(m, "se")].groupby(week).mean() for m in RP.MODELS + ["LSTM-24"]})
    weekly.index.name = "week"
    weekly.to_parquet(out_dir / "auction_weekly.parquet")
    same = sh.index.get_level_values("symbol").isin(auction_days["symbol"].unique())  # the stocks under the auction
    before = sh[(d >= "2026-01-01") & (d <= cfg["sample"]["main_end"]) & same][list(range(24))]
    before = before.div(before.sum(axis=1), axis=0).mean()
    after = actual[list(range(24))].mean()
    summary = json.loads((C.ROOT / "results" / "data_summary.json").read_text())
    # minute-bar volume against the exchange's daily volume, for the stocks under the auction only
    bhav = pd.read_parquet(C.ROOT / "data" / "derived" / "bhav_volume_2026.parquet").set_index(["symbol", "date"])
    days = panel.groupby(["symbol", "date"])[["day_volume", "regime"]].first()
    days = days[days.index.get_level_values("symbol").isin(auction_days["symbol"].unique())]
    r = P.reconcile(days["day_volume"], bhav["volume"]).join(days["regime"])
    rd = r.index.get_level_values("date")
    before_r = r[(rd >= "2026-01-01") & (rd < start)]["ratio"]
    after_r = r[(r["regime"] == "auction") & (rd >= start)]["ratio"]
    recon = {"stocks": int(r.index.get_level_values("symbol").nunique()),
             "before_median": float(before_r.median()), "after_median": float(after_r.median()),
             "net_gap": float(before_r.median() - after_r.median()),
             "before_p10_p90": before_r.quantile([.1, .9]).tolist(), "after_p10_p90": after_r.quantile([.1, .9]).tolist()}
    # subsamples: without the first 20 days (lags still mixing 25-bin and 24-bin days), before and from the change
    # of the pre-open session on 7 September 2026, and the monthly expiry days (settled on the auction price)
    cal = pd.read_parquet(C.ROOT / "data" / "derived" / "calendar.parquet")
    ld = losses.index.get_level_values("date")
    dates = sorted(set(ld))
    exp_flag = cal["expiry"].reindex(ld).fillna(False).to_numpy(dtype=bool)
    parts = {"after first 20 days": ld >= dates[20], "before 7 September": ld < pd.Timestamp("2026-09-07"),
             "from 7 September": ld >= pd.Timestamp("2026-09-07"), "expiry days": exp_flag,
             "other days": ~exp_flag}
    models = RP.MODELS + ["LSTM-24"]

    def part(rows) -> dict:
        sub = losses[rows]
        res = {"stock_days": int(len(sub)), "days": int(sub.index.get_level_values("date").nunique())}
        for m in models:
            diff = (sub[(m, "se")] - sub[("RM", "se")]).groupby(level="date").mean().to_numpy()
            res[m] = {"r2": float(1 - sub[(m, "se")].sum() / sub[("RM", "se")].sum()),
                      "te_reduction": float(1 - sub[(m, "te_bp")].mean() / sub[("RM", "te_bp")].mean()),
                      "p_se": float(T.dm_test(diff)[1]) if m != "RM" else float("nan")}
        return res

    subs = {k: part(v) for k, v in parts.items()}
    ex_dates = sorted(set(ld[exp_flag]))
    # the minute-bar to exchange volume gap by month, by stock, and on expiry days
    after_df = r[(r["regime"] == "auction") & (rd >= start)]
    a_dates = after_df.index.get_level_values("date")
    gap_month = (1 - after_df["ratio"]).groupby(a_dates.to_period("M").astype(str)).median()
    gap_stock = (1 - after_df["ratio"]).groupby(level="symbol").median()
    a_exp = cal["expiry"].reindex(a_dates).fillna(False).to_numpy(dtype=bool)
    # the auction itself, from NSE's daily closing-auction files: its quantity as a share of the exchange's daily
    # volume (which includes it), stock by stock
    auc_days = days[days["regime"] == "auction"].join(bhav["volume"], how="inner").join(
        CAS.read_all(C.ROOT / "data" / "raw" / "cas").set_index(["symbol", "date"]), how="left")
    share = auc_days["auction_qty"].astype(float) / auc_days["volume"]
    gap_d = (auc_days["volume"] - auc_days["day_volume"]) / auc_days["volume"]
    s_dates = auc_days.index.get_level_values("date")
    s_exp = cal["expiry"].reindex(s_dates).fillna(False).to_numpy(dtype=bool)
    by_day = auc_days.groupby(level="date")[["auction_qty", "volume"]].sum()
    day_share = by_day["auction_qty"].astype(float) / by_day["volume"]
    cas_out = {"stock_days": int(len(auc_days)), "with_record": int(auc_days["auction_qty"].notna().sum()),
               "median": float(share.median()), "mean": float(share.mean()),
               "p10_p90": share.quantile([0.1, 0.9]).round(4).tolist(),
               "expiry_median": float(share[s_exp].median()), "other_median": float(share[~s_exp].median()),
               "by_month_median": share.groupby(s_dates.to_period("M").astype(str)).median().round(4).to_dict(),
               "top_days": {f"{d:%Y-%m-%d}": round(float(v), 4) for d, v in day_share.nlargest(4).items()},
               "gap_minus_auction_median": float((gap_d - share).median()),
               "gap_covers_auction": float((gap_d >= share - 0.002).mean())}
    recon.update({"gap_by_month_median": gap_month.round(4).to_dict(),
                  "gap_by_stock_median_quantiles": gap_stock.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(4).tolist(),
                  "gap_mean": float((1 - after_df["ratio"]).mean()),
                  "gap_expiry_days_median": float((1 - after_df["ratio"][a_exp]).median()),
                  "gap_other_days_median": float((1 - after_df["ratio"][~a_exp]).median()),
                  "before_gap_median": float(1 - before_r.median())})
    out = {"stock_days": int(len(losses)), "days": int(losses.index.get_level_values("date").nunique()),
           "subsamples": subs, "expiry_dates": [f"{x:%Y-%m-%d}" for x in ex_dates], "auction_files": cas_out,
           "first_day": f"{losses.index.get_level_values('date').min():%Y-%m-%d}",
           "last_day": f"{losses.index.get_level_values('date').max():%Y-%m-%d}",
           "stocks": int(losses.index.get_level_values("symbol").nunique()),
           "profile_before_24_bins": before.round(5).tolist(), "profile_after": after.round(5).tolist(),
           "last_bin_share_before": float(before.iloc[-1]), "last_bin_share_after": float(after.iloc[-1]),
           "minute_to_exchange_volume": summary.get("minute_to_exchange_volume_2026"),
           "minute_to_exchange_auction_stocks": recon}
    (out_dir / "auction.json").write_text(json.dumps(out, indent=1) + "\n")
    print(acc.round(4).to_string())
    print(weekly.round(3).to_string())
    print(json.dumps({k: {m: v[m] for m in ("GBM", "Linear", "LSTM-24") if m in v} | {"n": v["stock_days"]}
                      for k, v in subs.items()}, indent=1))
    print(json.dumps({k: recon[k] for k in recon if k.startswith("gap") or k.startswith("before_gap")}, indent=1))


if __name__ == "__main__":
    main()
