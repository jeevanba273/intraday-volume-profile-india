"""Tables (paper/tables/*.tex), figures (paper/figures/*.pdf) and text numbers (paper/numbers.tex) from the results
of stages 01-12. The rules table (paper/tables/rules.tex) is written by hand from the SEBI circulars."""
from __future__ import annotations

import json

import pandas as pd

from ivp import config as C
from ivp import figures as FG
from ivp import paper_numbers as N
from ivp import paper_tables as PT

RES = C.ROOT / "results"
EVAL = RES / "eval"
PAPER = C.ROOT / "paper"
MODELS = ["RM", "RM-cal", "RM-EW", "RM-pool", "BDF", "Linear", "Lin+GBM", "GBM", "LSTM"]
DAYTYPE = ["RM", "RM-cal", "RM-EW", "BDF", "Linear", "GBM", "LSTM"]
YEARS = ["RM-EW", "BDF", "Linear", "GBM", "LSTM"]
ROBUST = ["RM-EW", "BDF", "Linear", "GBM", "LSTM"]
AUCTION = ["RM", "RM-EW", "BDF", "Linear", "GBM", "LSTM", "LSTM-24"]
FIGURE = ["BDF", "Linear", "GBM", "LSTM"]
# periods of the test years without single-stock futures (NSE derivatives bhavcopies; see 09_robustness.py)
GAPS = {"YESBANK": "2020--24", "TATAELXSI": "2020--24", "SUZLON": "2020--25", "WOCKPHARMA": "all",
        "SAMMAANCAP": "2024--25, 2026"}
WORDS = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}


def table_data(summary: dict, universe: dict, recon: dict) -> str:
    kept = summary["kept_by_regime"]
    rows = [PT.row(["Stocks (2015 traded-value ranks 1--" + str(universe["last_rank_used"]) + ")",
                    str(summary["stocks"])]),
            PT.row(["Period", f"{summary['first']} to {summary['last']}"]),
            PT.row(["Stock-days kept, continuous trading to 15:30", f"{kept['main']:,}".replace(",", "{,}")]),
            PT.row(["Stock-days kept, closing-auction period", f"{kept['auction']:,}".replace(",", "{,}")]),
            PT.row(["Stock-days dropped (abnormal sessions)", f"{summary['stock_days_dropped']:,}".replace(",", "{,}")]),
            PT.row(["Minute-bar / exchange volume, January--July 2026", PT.num(recon["before_median"], 3)]),
            PT.row(["Minute-bar / exchange volume, closing-auction period", PT.num(recon["after_median"], 3)])]
    skipped = ", ".join(s["symbol"] for s in universe["skipped"])
    note = ("One-minute bars of NSE cash-market trades. The stocks are the most traded of 2015 by traded value with "
            f"one-minute bars from January 2016; skipped for lack of minute data: {PT.esc(skipped)}. A stock-day is "
            "dropped if fewer than 80\\% of its session minutes have trades, more than five of its bins are empty, it "
            "has bars after the close, or trading stopped for more than 30 minutes (special sessions, the 24 February "
            "2021 outage and the March 2020 market-wide halts). Minute-bar / exchange volume: median ratio of the "
            f"day's volume in the one-minute bars to the total traded quantity in the NSE daily bhavcopy, for the "
            f"{recon['stocks']} stocks under the closing auction.")
    return PT.wrap(rows, None, "lr", "Data", "tab:data", note)


def table_stocks(universe: dict) -> str:
    phases = pd.read_csv(C.ROOT / "data" / "settlement_phases.csv", comment="#")
    ph = dict(zip(phases["symbol"], phases["first_physical_expiry"]))
    ph["SUZLON"] = "before 2019"
    return PT.stocks(universe["ranks"], ph, GAPS)


def pp(x: float, d: int = 2) -> str:
    """A difference of proportions in percentage points."""
    return PT.num(100 * x, d)


def main() -> None:
    PAPER.joinpath("tables").mkdir(parents=True, exist_ok=True)

    def load(name: str):
        return json.loads((EVAL / name).read_text())

    summary = json.loads((RES / "data_summary.json").read_text())
    universe = json.loads((C.ROOT / "data" / "derived" / "universe.json").read_text())
    tune = json.loads((RES / "tuning.json").read_text())
    net = json.loads((RES / "tuning_lstm.json").read_text())["best"]
    gate = json.loads((RES / "gate.json").read_text())
    longw = json.loads((RES / "long_window_check.json").read_text())
    rt_windows = {int(k): v for k, v in load("rm_realtime_windows.json").items()}
    timing_trees = json.loads((RES / "forecasts" / "timing_trees.json").read_text())
    timing_lstm = json.loads((RES / "forecasts" / "timing_lstm.json").read_text())
    # the trees started from the linear forecast were refitted with an out-of-sample base for choosing the rounds
    rounds = json.loads((RES / "forecasts" / "timing_lingbm.json").read_text())
    acc = pd.read_parquet(EVAL / "accuracy.parquet")
    by_type = pd.read_parquet(EVAL / "by_day_type.parquet")
    by_bin = pd.read_parquet(EVAL / "by_bin.parquet")
    by_year = pd.read_parquet(EVAL / "by_year.parquet")
    robust = pd.read_parquet(EVAL / "robust.parquet")
    closing = pd.read_parquet(EVAL / "closing_share.parquet")
    auc = pd.read_parquet(EVAL / "auction.parquet")
    losses = pd.read_parquet(EVAL / "losses_main.parquet")
    auction, boot, te, misc = load("auction.json"), load("bootstrap.json"), load("te_distribution.json"), load("misc.json")
    per_stock, oct19 = load("per_stock.json"), load("closing_share_oct2019.json")
    close_bias, settle, minutes = load("expiry_close_bias.json"), load("settlement.json"), load("close_minutes.json")
    variants_path = EVAL / "variants.json"
    variants = json.loads(variants_path.read_text()) if variants_path.exists() else None
    recon = auction["minute_to_exchange_auction_stocks"]
    caf = auction["auction_files"]
    if caf["with_record"] != caf["stock_days"]:
        raise ValueError("the text says every auction stock-day has a record in the exchange's auction files")
    tops = sorted(pd.Timestamp(d) for d in caf["top_days"])
    top_days = ", ".join(f"{d.day} {d:%B}" for d in tops[:-1]) + f" and {tops[-1].day} {tops[-1]:%B}"
    if not (0.25 <= min(caf["top_days"].values()) and max(caf["top_days"].values()) < 0.36):
        raise ValueError("the text says a quarter to a third of the volume on the top days")
    holm = per_stock["wins_vs_rm_se_holm"]
    bias = close_bias["pp_forecast_minus_actual_15_00_15_30"]
    if not (bias["RM"] < 0 < bias["GBM"] and bias["LSTM"] > 0):
        raise ValueError(f"the expiry-day text assumes RM below and the learning models above the actual share: {bias}")
    if not (settle["did"]["beta"] < 0 and settle["did_stacked"]["beta"] < 0):
        raise ValueError("the settlement text assumes a smaller excess after the move")

    # expiry-day tests: paired t-tests on the daily means (the expiry days are a month apart)
    paired = close_bias["paired_t_p_expiry_days"]
    for m in MODELS:
        if m != "RM":
            by_type.loc[("expiry", m), "dm_p_se"] = paired[f"{m}|se"]
            by_type.loc[("expiry", m), "dm_p_te"] = paired[f"{m}|te_bp"]
    ci = {m: tuple(boot[f"{m}|se"]["ci"]) for m in MODELS if f"{m}|se" in boot}
    last_day = f"{pd.Timestamp(auction['last_day']).day} {pd.Timestamp(auction['last_day']):%B %Y}"
    tables = {"data": table_data(summary, universe, recon), "stocks": table_stocks(universe),
              "accuracy": PT.accuracy(acc, MODELS, ci), "vwap": PT.vwap(acc, MODELS, te),
              "daytype": PT.day_type(by_type, DAYTYPE), "closing": PT.closing_share(closing),
              "settlement": PT.settlement(settle),
              "auction": PT.auction(auc, AUCTION, auction["days"], auction["stock_days"], last_day),
              "robust": PT.robust(robust, ROBUST), "byyear": PT.by_year(by_year, YEARS)}
    if variants is not None:
        tables["variants"] = PT.variants(variants)
    tables["eventtime"] = PT.event_time(settle["event_time"])
    env_path = C.ROOT / "results" / "environment.json"
    if env_path.exists():  # chosen settings, software, machine and run times (Computation and reproducibility)
        fdir = C.ROOT / "results" / "forecasts"
        secs = lambda name, key: sum(r[key] for r in json.loads((fdir / name).read_text()))  # noqa: E731
        tables["settings"] = PT.settings({
            "tuning": tune, "tuning_lstm": json.loads((C.ROOT / "results" / "tuning_lstm.json").read_text()),
            "environment": json.loads(env_path.read_text()),
            "run_minutes": {"trees": secs("timing_trees.json", "trees_s") / 60,
                            "lstm": secs("timing_lstm.json", "lstm_s") / 60,
                            "lingbm_refit": secs("timing_lingbm_oos.json", "trees_s") / 60}})
    for name, tex in tables.items():
        (PAPER / "tables" / f"{name}.tex").write_text(tex, encoding="utf-8")

    sh_mean = pd.Series(summary["mean_share_by_bin_main"])
    gain = pd.DataFrame({m: 100 * (1 - by_bin[m] / by_bin["RM"]) for m in FIGURE})
    if not (gain.loc[0, "BDF"] < 0 and gain.loc[23, "BDF"] < 0 and gain.loc[0, "GBM"] > 0 and gain.loc[23, "GBM"] > 0):
        raise ValueError("the text assumes BDF loses and LightGBM gains in the first and the 15:00 bin")
    FG.gain_by_bin(gain, PAPER / "figures" / "gain_by_bin.pdf")
    prof = load("profiles.json")
    FG.profile(pd.DataFrame(prof["day_type"]), pd.DataFrame({"January-July 2026": auction["profile_before_24_bins"],
                                                             "Closing-auction period": auction["profile_after"]}),
               PAPER / "figures" / "profile.pdf")

    r2 = acc["r2"]
    ted = {m: losses[(m, "te_bp")] for m in MODELS}
    top10 = ted["Linear"].nlargest(10).index
    trimmed = {m: float((x.drop(top10) ** 2).mean() ** 0.5) for m, x in ted.items()}
    yes = ("YESBANK", pd.Timestamp("2020-03-09"))
    late = [y for y in by_year.index.get_level_values("year").unique() if y >= 2023]
    gbm_late = [by_year.loc[(y, "GBM"), "r2"] for y in late]
    last5 = [v["last_5_minutes"] for v in minutes.values()]
    subs = auction["subsamples"]
    alpha_exp = len(str(int(tune["linear_alpha"]))) - 1
    if 10 ** alpha_exp != tune["linear_alpha"]:
        raise ValueError("the text writes the ridge penalty as a power of ten")

    def count(n: int) -> str:
        return f"{n:,}".replace(",", "{,}")

    def gap_ci(key: str) -> str:
        return "[" + ", ".join(pp(x) for x in boot[key]["ci"]) + "]"

    macros = {
        # data and setting
        "NStocks": str(summary["stocks"]), "StockDays": count(summary["stock_days_kept"]),
        "FirstBinShare": PT.pct(sh_mean.iloc[0]), "LastBinShare": PT.pct(sh_mean.iloc[-1]),
        "PreAuctionRatio": PT.pct(recon["before_median"]) + r"\%",
        "LastFiveMin": PT.pct(min(last5)), "LastFiveMax": PT.pct(max(last5)),
        "TestStockDays": count(int(by_type["n"].xs("RM", level="model").sum())),
        "ExpiryDays": str(prof["expiry_dates"]),
        # settings
        "RmWindow": str(tune["rm_window"]), "BdfWindow": str(tune["bdf_window"]),
        "BdfFactors": str(tune["bdf_factors"]),
        "RmGainBeyondOneTwenty": PT.pct(1 - tune["rm_valid_mse"]["250"] / tune["rm_valid_mse"]["120"], 2),
        "EwHalfLife": str(tune["ewma_halflife"]), "PoolWeight": PT.num(tune["pool_weight"], 1),
        "LinearAlpha": f"10^{{{alpha_exp}}}",
        "GbmLeaves": str(tune["gbm"]["num_leaves"]), "GbmRate": PT.num(tune["gbm"]["learning_rate"], 2),
        "GbmMinData": str(tune["gbm"]["min_data_in_leaf"]),
        "GbmGridSpread": PT.num(100 * (max(r["valid_l2"] for r in tune["grid"])
                                       / min(r["valid_l2"] for r in tune["grid"]) - 1), 1),
        "LongWindowBase": PT.num(longw["base_inputs"]["mse_pp2"], 3),
        "LongWindowWith": PT.num(longw["with_250_day_means"]["mse_pp2"], 3),
        "LstmHidden": str(net["hidden"]), "LstmDropout": PT.num(net["dropout"], 1),
        "LstmLookback": str(net["lookback"]),
        "GatePct": PT.num(gate["gbm_vs_rm_pct"], 1), "GateLongPct": PT.pct(misc["gbm_vs_rm_2020_2021"]),
        # accuracy
        "EwRsq": PT.pct(r2["RM-EW"]), "PoolRsq": PT.pct(r2["RM-pool"]), "LinearRsq": PT.pct(r2["Linear"]),
        "GbmRsq": PT.pct(r2["GBM"]), "LstmRsq": PT.pct(r2["LSTM"]), "BdfRsq": PT.pct(r2["BDF"]),
        "LinearCi": PT.interval(ci["Linear"]), "GbmCi": PT.interval(ci["GBM"]), "LstmCi": PT.interval(ci["LSTM"]),
        "BdfCi": PT.interval(ci["BDF"]), "GbmLstmP": PT.prel(acc.loc["LSTM", "dm_p_gbm"]),
        "LstmWinsHolm": str(holm["LSTM"]), "GbmWinsHolm": str(holm["GBM"]), "LinearWinsHolm": str(holm["Linear"]),
        "GbmRsqTwentyDay": PT.pct(robust.loc[("rolling mean over 20 days", "GBM"), "r2"]),
        "LstmRsqTwentyDay": PT.pct(robust.loc[("rolling mean over 20 days", "LSTM"), "r2"]),
        "GbmRsqRealTime": PT.pct(robust.loc[("rolling mean, window chosen each year", "GBM"), "r2"]),
        "LstmRsqRealTime": PT.pct(robust.loc[("rolling mean, window chosen each year", "LSTM"), "r2"]),
        "RealTimeWindowLate": str(rt_windows[max(rt_windows)]),
        "RealTimeWindowFirst": str(rt_windows[min(rt_windows)]),
        "TreesMinutes": PT.num(sum(r["trees_s"] for r in timing_trees) / 60, 0),
        "LstmMinutes": PT.num(sum(r["lstm_s"] for r in timing_lstm) / 60, 0),
        "EventPre": PT.pct(-pd.Series({int(k): v for k, v in settle["event_time"].items()}).loc[:-1].mean()),
        "EventPost": PT.pct(-pd.Series({int(k): v for k, v in settle["event_time"].items()}).loc[0:].mean()),
        "LinearShareOfGain": PT.num(100 * r2["Linear"] / r2["GBM"], 0),
        "GbmLinearGap": pp(boot["GBM-Linear|se"]["estimate"]), "GbmLinearCi": gap_ci("GBM-Linear|se"),
        "GbmLinearP": PT.prel(acc.loc["GBM", "dm_p_linear"]),
        "LstmLinearGap": pp(boot["LSTM-Linear|se"]["estimate"]), "LstmLinearCi": gap_ci("LSTM-Linear|se"),
        "LstmLinearP": PT.prel(acc.loc["LSTM", "dm_p_linear"]),
        "LinGbmLinearGap": pp(boot["Lin+GBM-Linear|se"]["estimate"]), "LinGbmLinearCi": gap_ci("Lin+GBM-Linear|se"),
        "LinGbmLinearP": PT.prel(acc.loc["Lin+GBM", "dm_p_linear"]),
        "LinGbmRoundsMax": count(max(r["lin_gbm_rounds"] for r in rounds)),
        "LinGbmOneRound": WORDS[sum(r["lin_gbm_rounds"] == 1 for r in rounds)],
        "GbmRsqFirstYear": PT.pct(by_year.loc[(2020, "GBM"), "r2"]),
        "GbmPFirstYear": PT.prel(by_year.loc[(2020, "GBM"), "dm_p_se"]),
        "GbmRsqLowLate": PT.pct(min(gbm_late)), "GbmRsqHighLate": PT.pct(max(gbm_late)),
        "MidDayMaxGap": PT.num(gain.loc[4:21, FIGURE].abs().to_numpy().max(), 1),
        "OpenCloseErrorShare": PT.pct(by_bin["RM"][[0, 23, 24]].sum() / by_bin["RM"].sum()),
        "BdfFirstBinLoss": PT.num(-gain.loc[0, "BDF"], 1), "BdfFifteenLoss": PT.num(-gain.loc[23, "BDF"], 1),
        "GbmFirstBinGain": PT.num(gain.loc[0, "GBM"], 1), "GbmFifteenGain": PT.num(gain.loc[23, "GBM"], 1),
        "GbmRsqNoOpen": PT.pct(robust.loc[("opening bin left out", "GBM"), "r2"]),
        "LstmRsqNoOpen": PT.pct(robust.loc[("opening bin left out", "LSTM"), "r2"]),
        # tracking error
        "RmTe": PT.num(acc.loc["RM", "te_bp"], 2), "GbmTe": PT.num(acc.loc["GBM", "te_bp"], 2),
        "GbmTeRed": PT.pct(acc.loc["GBM", "te_reduction"]), "LinearTeRed": PT.pct(acc.loc["Linear", "te_reduction"]),
        "LstmTeRed": PT.pct(acc.loc["LSTM", "te_reduction"]),
        "GbmTeGainBp": PT.num(acc.loc["RM", "te_bp"] - acc.loc["GBM", "te_bp"], 2),
        "RupeeGain": PT.num(round((acc.loc["RM", "te_bp"] - acc.loc["GBM", "te_bp"]) * 1000, -1), 0),
        "RmTeMedian": PT.num(te["RM"]["p50"], 2), "GbmTeMedian": PT.num(te["GBM"]["p50"], 2),
        "RmTeNinety": PT.num(te["RM"]["p90"], 2), "GbmTeNinety": PT.num(te["GBM"]["p90"], 2),
        "GbmTeWinShare": PT.pct(te["GBM"]["share_better_than_rm"]),
        "LinearTopTenShare": PT.pct((ted["Linear"][top10] ** 2).sum() / (ted["Linear"] ** 2).sum()),
        "RmsTrimMin": PT.num(min(trimmed.values()), 1), "RmsTrimMax": PT.num(max(trimmed.values()), 1),
        "YesLinearTe": PT.num(ted["Linear"][yes], 0), "YesLstmTe": PT.num(ted["LSTM"][yes], 0),
        "YesRmTe": PT.num(ted["RM"][yes], 1),
        "MeanSignedMin": PT.num(min(te[m]["mean_signed"] for m in MODELS), 2),
        "MeanSignedMax": PT.num(max(te[m]["mean_signed"] for m in MODELS), 2),
        # expiry days
        "ExpiryRmTe": PT.num(by_type.loc[("expiry", "RM"), "te_bp"], 2),
        "ExpiryGbmTe": PT.num(by_type.loc[("expiry", "GBM"), "te_bp"], 2),
        "ExpiryGbmTeRed": PT.pct(by_type.loc[("expiry", "GBM"), "te_reduction"]),
        "ExpiryLstmTeRed": PT.pct(by_type.loc[("expiry", "LSTM"), "te_reduction"]),
        "ExpiryRmCalTeRed": PT.pct(by_type.loc[("expiry", "RM-cal"), "te_reduction"]),
        "ExpiryCloseShare": PT.num(close_bias["actual_share_15_00_15_30"], 1),
        "ExpiryBiasRm": PT.num(abs(bias["RM"]), 1), "ExpiryBiasRmCal": PT.num(bias["RM-cal"], 1),
        "ExpiryBiasGbm": PT.num(bias["GBM"], 1), "ExpiryBiasLstm": PT.num(bias["LSTM"], 1),
        "ExpirySwapGbm": PT.num(close_bias["te_bp_expiry_days"]["RM with GBM close"], 2),
        "ExpirySwapRm": PT.num(close_bias["te_bp_expiry_days"]["GBM with RM close"], 2),
        "ExpirySwapActual": PT.num(close_bias["te_bp_expiry_days"]["RM with Actual close"], 2),
        # closing half hour and settlement
        "ClosingExpirySixteen": PT.pct(closing.loc[2016, "expiry"]),
        "ClosingExpirySeventeen": PT.pct(closing.loc[2017, "expiry"]),
        "ClosingExpiryTwenty": PT.pct(closing.loc[2020, "expiry"]),
        "ClosingExpiryTwentyFive": PT.pct(closing.loc[2025, "expiry"]),
        "ClosingPlainSixteen": PT.pct(closing.loc[2016, "plain"]),
        "ClosingPlainTwenty": PT.pct(closing.loc[2020, "plain"]),
        "ClosingPlainTwentySix": PT.pct(closing.loc[2026, "plain"]),
        "ClosingBeforeOct": PT.pct(oct19["before"]), "ClosingAfterOct": PT.pct(oct19["after"]),
        "OrdinaryBeforeOct": PT.pct(oct19["ordinary_before"]), "OrdinaryAfterOct": PT.pct(oct19["ordinary_after"]),
        "SettleExcessBefore": PT.pct(settle["mean_y_before_move"]),
        "SettleDates": str(settle["did"]["dates"]), "SettleMoved": str(settle["groups"]["moved_by_sep2019"]),
        "SettleControls": str(settle["groups"]["moved_oct2019"]),
        "SettleBeta": PT.num(abs(100 * settle["did"]["beta"]), 1), "SettleP": PT.prel(settle["did"]["p_stock"]),
        "SettleStackedBeta": PT.num(abs(100 * settle["did_stacked"]["beta"]), 1),
        "SettleStackedP": PT.prel(settle["did_stacked"]["p_stock"]),
        "SettlePlaceboBeta": PT.num(100 * settle["placebo"]["beta"], 1), "SettlePlaceboP": PT.prel(settle["placebo"]["p_stock"]),
        "SettleLongBeta": PT.num(abs(100 * settle["did_2017_on"]["beta"]), 1),
        "SettlePlaceboLongBeta": PT.num(100 * settle["placebo_2017_on"]["beta"], 1),
        "SettlePlaceboLongP": PT.prel(settle["placebo_2017_on"]["p_stock"]),
        # auction
        "AuctionLastDay": last_day, "AuctionStocks": str(auction["stocks"]), "AuctionDays": str(auction["days"]),
        "AuctionGapBefore": PT.pct(1 - recon["before_median"]), "AuctionShareNet": PT.pct(recon["net_gap"]),
        "AuctionShareMedian": PT.pct(caf["median"]), "AuctionShareMean": PT.pct(caf["mean"]),
        "AuctionShareExpiry": PT.pct(caf["expiry_median"]), "AuctionShareOther": PT.pct(caf["other_median"]),
        "AuctionShareAug": PT.pct(caf["by_month_median"]["2026-08"]),
        "AuctionShareNov": PT.pct(caf["by_month_median"]["2026-11"]),
        "AuctionTopDays": top_days, "GapMinusAuction": PT.pct(caf["gap_minus_auction_median"]),
        "AuctionTopLow": PT.pct(min(caf["top_days"].values())), "AuctionTopHigh": PT.pct(max(caf["top_days"].values())),
        "AuctionLinearTeP": PT.prel(auc.loc["Linear", "dm_p_te_rm"]),
        "LastTwoBefore": PT.pct(sum(auction["profile_before_24_bins"][-2:])),
        "LastTwoAfter": PT.pct(sum(auction["profile_after"][-2:])),
        "AuctionGbmRsq": PT.pct(auc.loc["GBM", "r2"]), "AuctionLinearRsq": PT.pct(auc.loc["Linear", "r2"]),
        "AuctionGbmP": PT.prel(auc.loc["GBM", "dm_p_rm"]), "AuctionGbmLinearP": PT.prel(auc.loc["GBM", "dm_p_linear"]),
        "AuctionGbmTeRed": PT.pct(auc.loc["GBM", "te_reduction"]),
        "AuctionGbmTeP": PT.prel(auc.loc["GBM", "dm_p_te_rm"]),
        "AuctionGbmRsqLate": PT.pct(subs["after first 20 days"]["GBM"]["r2"]),
        "AuctionGbmRsqPre": PT.pct(subs["before 7 September"]["GBM"]["r2"]),
        "AuctionGbmRsqPost": PT.pct(subs["from 7 September"]["GBM"]["r2"]),
        "AuctionEwRsq": PT.pct(auc.loc["RM-EW", "r2"]), "AuctionLstmRsq": PT.pct(auc.loc["LSTM", "r2"]),
        "AuctionLstmTwentyFourRsq": PT.pct(auc.loc["LSTM-24", "r2"]),
        "AuctionLstmTwentyFourP": PT.prel(auc.loc["LSTM-24", "dm_p_rm"]),
        "AuctionLstmTwentyFourTeRed": PT.pct(auc.loc["LSTM-24", "te_reduction"]),
    }
    if variants is not None:
        f20 = variants["GBM-from-2020"]
        if not (f20["close_bias_pp_GBM-from-2020"] < 0 < f20["close_bias_pp_GBM-1seed"]):
            raise ValueError("the text says the model trained from 2020 puts too little into the close")
        v = variants
        macros.update({"VarByStockLinear": PT.pct(v["Linear-by-stock"]["r2_vs_rm"]),
                       "VarByStockGbm": PT.pct(v["GBM-by-stock"]["r2_vs_rm"]),
                       "GbmOneSeedRsq": PT.pct(v["GBM-1seed"]["r2_vs_rm"]),
                       "GbmSeedGain": pp(r2["GBM"] - v["GBM-1seed"]["r2_vs_rm"]),
                       "VarVolumeLinearGap": pp(v["Linear-no-volume"]["ref_r2_vs_rm"]
                                                - v["Linear-no-volume"]["r2_vs_rm"], 1),
                       "VarVolumeGbmGap": pp(v["GBM-1seed"]["r2_vs_rm"] - v["GBM-no-volume"]["r2_vs_rm"], 1),
                       "VarCalendarLinearGap": pp(v["Linear-no-calendar"]["ref_r2_vs_rm"]
                                                  - v["Linear-no-calendar"]["r2_vs_rm"], 1),
                       "VarCalendarGbmGap": pp(v["GBM-1seed"]["r2_vs_rm"] - v["GBM-no-calendar"]["r2_vs_rm"], 1),
                       "VarMarketLinearGap": pp(v["Linear-no-market"]["ref_r2_vs_rm"]
                                                - v["Linear-no-market"]["r2_vs_rm"], 1),
                       "VarMarketGbmP": PT.prel(v["GBM-no-market"]["p_vs_ref"]),
                       "VarStockLinearGap": pp(v["Linear-no-stock"]["ref_r2_vs_rm"] - v["Linear-no-stock"]["r2_vs_rm"], 1),
                       "VarStockGbmGap": pp(v["GBM-1seed"]["r2_vs_rm"] - v["GBM-no-stock"]["r2_vs_rm"], 1),
                       "FromTwentyBias": PT.num(abs(f20["close_bias_pp_GBM-from-2020"]), 1),
                       "FromTwentyFullBias": PT.num(f20["close_bias_pp_GBM-1seed"], 1),
                       "FromTwentyRsq": PT.pct(f20["r2_vs_rm"]), "FromTwentyRefRsq": PT.pct(f20["ref_r2_vs_rm"]),
                       "FromTwentyP": PT.prel(f20["p_vs_ref"]),
                       "LstmOwnRsq": PT.pct(variants["LSTM-own"]["r2_vs_rm"]),
                       "LstmOwnP": PT.prel(variants["LSTM-own"]["p_vs_ref"])})
    if (EVAL / "midcap.json").exists():  # the check on less traded stocks (scripts/13_midcap.py)
        mid = load("midcap.json")
        macc = pd.read_parquet(EVAL / "midcap_accuracy.parquet")
        mboot = load("midcap_bootstrap.json")
        mci = {m: tuple(v) for m, v in mid["ci"].items() if m in MODELS}
        grad = pd.read_parquet(EVAL / "gradient.parquet")
        note = (f"The {mid['stocks']} NSE stocks ranked {mid['rank_from']} to {mid['rank_to']} by 2015 traded value "
                f"that have one-minute bars from January 2016, on {count(mid['test_stock_days'])} stock-days from "
                "January 2020 to July 2026, forecast with the models and settings of Table~\\ref{tab:accuracy}, "
                "unchanged and refitted yearly on these stocks; the protocol was fixed before the run.")
        (PAPER / "tables" / "midcap.tex").write_text(PT.accuracy(
            macc, MODELS, mci, label="tab:midcap", caption="Accuracy for less traded stocks (ranks 56 to 155 of 2015)",
            sample_note=note), encoding="utf-8")
        (PAPER / "tables" / "gradient.tex").write_text(PT.gradient(grad, ["RM-EW", "BDF", "Linear", "GBM", "LSTM"]),
                                                       encoding="utf-8")
        mr2, mh = macc["r2"], mid["wins_vs_rm_se_holm"]
        g = grad.set_index("group")
        mgap = lambda key: "[" + ", ".join(pp(x) for x in mboot[key]["ci"]) + "]"  # noqa: E731
        macros |= {
            "MidStocks": str(mid["stocks"]), "MidRankFrom": str(mid["rank_from"]), "MidRankTo": str(mid["rank_to"]),
            "MidSkipped": str(mid["skipped_no_minute_data"]), "MidStockDays": count(mid["test_stock_days"]),
            "MidDroppedPct": PT.num(100 * mid["stock_days_dropped"]
                                    / (mid["stock_days_dropped"] + mid["stock_days_kept_main"]), 1),
            "MidLinearRsq": PT.pct(mr2["Linear"]), "MidGbmRsq": PT.pct(mr2["GBM"]), "MidLstmRsq": PT.pct(mr2["LSTM"]),
            "MidEwRsq": PT.pct(mr2["RM-EW"]), "MidBdfRsq": PT.pct(mr2["BDF"]), "MidLinGbmRsq": PT.pct(mr2["Lin+GBM"]),
            "MidLinearCi": PT.interval(mci["Linear"]), "MidGbmCi": PT.interval(mci["GBM"]),
            "MidLstmCi": PT.interval(mci["LSTM"]),
            "MidGbmLinearGap": pp(mboot["GBM-Linear|se"]["estimate"]), "MidGbmLinearCi": mgap("GBM-Linear|se"),
            "MidLstmLinearGap": pp(mboot["LSTM-Linear|se"]["estimate"]), "MidLstmLinearCi": mgap("LSTM-Linear|se"),
            "MidLinearShareOfGain": PT.num(100 * mr2["Linear"] / mr2["GBM"], 0),
            "MidLinearTeRed": PT.pct(macc.loc["Linear", "te_reduction"]),
            "MidGbmTeRed": PT.pct(macc.loc["GBM", "te_reduction"]),
            "MidLstmTeRed": PT.pct(macc.loc["LSTM", "te_reduction"]),
            "MidLinearWinsHolm": str(mh["Linear"]), "MidGbmWinsHolm": str(mh["GBM"]), "MidLstmWinsHolm": str(mh["LSTM"]),
            "GradGbmMin": PT.pct(g["GBM"].min()), "GradGbmMax": PT.pct(g["GBM"].max()),
            "GradLstmMin": PT.pct(g["LSTM"].min()), "GradLstmMax": PT.pct(g["LSTM"].max()),
            "GradLinearMin": PT.pct(g["Linear"].min()), "GradLinearMax": PT.pct(g["Linear"].max()),
            "GradGbmTop": PT.pct(g["GBM"].iloc[0]), "GradGbmBottom": PT.pct(g["GBM"].iloc[-1]),
            "MidRmMse": PT.num(macc.loc["RM", "se"], 2), "MainRmMse": PT.num(acc.loc["RM", "se"], 2)}
        if not (mr2["LSTM"] > 0 and mr2["GBM"] > 0 and mr2["Linear"] > 0 and mr2["BDF"] < 0):
            raise ValueError("the mid-cap text assumes positive learning gains and a negative component model")
    (PAPER / "numbers.tex").write_text(N.write(macros), encoding="utf-8")
    print(json.dumps(macros, indent=1))


if __name__ == "__main__":
    main()
