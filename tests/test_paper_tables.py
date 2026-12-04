import numpy as np
import pandas as pd
import pytest

from ivp import paper_numbers as N
from ivp import paper_tables as PT


def test_formatting_helpers():
    assert PT.num(0.123456, 3) == "0.123" and PT.num(np.nan) == "" and PT.num(-1.5, 1) == "$-$1.5"
    assert PT.pct(0.0512, 1) == "5.1" and PT.pval(0.0004) == "$<$0.001" and PT.pval(0.0312) == "0.031"
    assert PT.esc("R&D 5%") == r"R\&D 5\%"


def test_p_value_relation_for_the_text():
    assert PT.prel(0.0002) == "$p<0.001$" and PT.prel(0.0412) == "$p=0.041$"


def test_table_wrapper_has_caption_label_and_note():
    t = PT.wrap([PT.row(["a", "1"])], PT.row(["Model", "MSE"]), "lr", "A caption", "tab:x", "A note.")
    assert r"\caption{A caption}" in t and r"\label{tab:x}" in t and "A note." in t
    assert t.count(r"\toprule") == 1 and r"a & 1 \\" in t


def test_accuracy_table_rows_follow_the_model_order():
    acc = pd.DataFrame({"se": [2.0, 1.5], "ae": [1.0, 0.9], "slicing": [3.1, 3.0], "r2": [0.0, 0.25],
                        "dm_p_rm": [np.nan, 0.001], "dm_p_bdf": [0.2, 0.01], "in_mcs": [False, True],
                        "te_bp": [5.0, 4.0], "te_rms": [7.0, 6.0], "te_reduction": [0.0, 0.2], "dm_p_te_rm": [np.nan, 0.04]},
                       index=["RM", "GBM"])
    acc["dm_p_linear"] = [0.5, 0.0002]
    t = PT.accuracy(acc, models=["RM", "GBM"])
    assert t.index("Rolling mean") < t.index("LightGBM") and "25.0" in t and "$p$, Lin." in t


def test_macros_are_letters_only_and_refuse_missing_values():
    assert N.macro("GbmRsq", "25.0") == r"\newcommand{\GbmRsq}{25.0}"
    with pytest.raises(ValueError):
        N.macro("Gbm2", "1")
    with pytest.raises(ValueError):
        N.macro("Gbm", "nan")


def test_a_value_that_rounds_to_zero_has_no_minus_sign():
    assert PT.num(-0.0004, 1) == "0.0" and PT.pct(-0.00001, 1) == "0.0"


def _by(models, extra=None):
    rows = {}
    for d in ("expiry", "ordinary"):
        for m in models:
            rows[(d, m)] = {"se": 7.0, "te_bp": 12.0, "r2": 0.05, "dm_p_se": 0.01, "dm_p_te": 0.0001, "n": 10}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(["day", "model"])


def test_day_type_table_has_both_day_types_and_model_labels():
    t = PT.day_type(_by(["RM", "GBM"]), models=["RM", "GBM"])
    assert "Expiry days" in t and "Ordinary days" in t and "LightGBM" in t and "$<$0.001" in t


def test_closing_share_table_lists_years():
    cs = pd.DataFrame({"ordinary": [0.18, 0.15], "expiry": [0.38, 0.16]}, index=pd.Index([2016, 2020], name="year"))
    t = PT.closing_share(cs)
    assert "2016" in t and "38.0" in t and "16.0" in t


def test_auction_table_reports_accuracy_and_tracking_error():
    acc = pd.DataFrame({"se": [8.6, 8.3], "r2": [0.0, 0.036], "dm_p_rm": [np.nan, 0.0001], "te_bp": [8.97, 8.80],
                        "te_reduction": [0.0, 0.019], "dm_p_te_rm": [np.nan, 0.0054]}, index=["RM", "GBM"])
    t = PT.auction(acc, models=["RM", "GBM"], days=84, stock_days=4032, last_day="3 December 2026")
    assert "3.6" in t and "0.005" in t and "(84 trading days, 4{,}032 stock-days)" in t
    assert "3 August to 3 December 2026" in t and "4 December" not in t


def test_by_year_table_has_one_row_per_year_with_r2_and_tests():
    idx = pd.MultiIndex.from_product([[2020, 2021], ["RM", "Linear", "GBM"]], names=["year", "model"])
    by = pd.DataFrame({"r2": [0, -0.02, 0.005, 0, 0.006, 0.018], "dm_p_se": [np.nan, 0.15, 0.5, np.nan, 0.58, 0.007],
                       "dm_p_lin": [np.nan, np.nan, 0.04, np.nan, np.nan, 0.03], "rm_se": [6.0] * 6,
                       "n": [10] * 6}, index=idx)
    t = PT.by_year(by, models=["Linear", "GBM"])
    assert t.index("2020") < t.index("2021") and "1.8" in t and "0.007" in t and r"\label{tab:byyear}" in t


def test_robust_table_rows_follow_variants():
    idx = pd.MultiIndex.from_product([["base", "2020 left out"], ["RM", "GBM"]], names=["variant", "model"])
    r = pd.DataFrame({"se": [7.0, 6.6, 7.1, 6.7], "r2": [0.0, 0.05, 0.0, 0.054], "n": [10] * 4}, index=idx)
    t = PT.robust(r, models=["RM", "GBM"])
    assert t.index("Main sample") < t.index("2020 left out") and "5.4" in t


def test_robust_table_shows_the_benchmark_re_chosen_each_year_and_explains_it():
    idx = pd.MultiIndex.from_product([["base", "rolling mean over 20 days", "rolling mean, window chosen each year"],
                                      ["RM", "GBM"]], names=["variant", "model"])
    r = pd.DataFrame({"se": [7.0, 6.6] * 3, "r2": [0.0, 0.05, 0.0, 0.05, 0.0, 0.03], "n": [10] * 6}, index=idx)
    t = PT.robust(r, models=["RM", "GBM"])
    assert t.index("rolling mean over 20 days") < t.index("Benchmark: rolling mean, window chosen each year")
    assert "chosen again before each test year" in t


def test_table_notes_contain_no_control_characters():
    by = _by(["RM", "GBM"])
    acc = pd.DataFrame({"se": [8.6, 8.3], "r2": [0.0, 0.036], "dm_p_rm": [np.nan, 0.0001], "te_bp": [8.97, 8.80],
                        "te_reduction": [0.0, 0.019], "dm_p_te_rm": [np.nan, 0.0054]}, index=["RM", "GBM"])
    for t in (PT.day_type(by, ["RM", "GBM"]), PT.auction(acc, ["RM", "GBM"], 84, 4032, "3 December 2026")):
        assert "\r" not in t and "\t" not in t and r"\ref{tab:accuracy}" in t


def test_stock_table_lists_symbols_by_rank_with_settlement_batch_and_gaps():
    ranks = {"BBB": 2, "AAA": 1, "M&M": 3}
    phases = {"AAA": "2019-10", "BBB": "2019-07"}
    t = PT.stocks(ranks, phases, gaps={"BBB": "2020 to 2024"}, columns=1)
    lines = [l for l in t.splitlines() if l.endswith(r"\\") and l[0].isdigit()]
    assert lines[0].startswith("1 & AAA & Oct 2019") and lines[1].startswith("2 & BBB & Jul 2019 & 2020 to 2024")
    assert r"M\&M" in lines[2] and "tab:stocks" in t


def _acc():
    acc = pd.DataFrame({"se": [2.0, 1.5], "ae": [1.0, 0.9], "slicing": [3.1, 3.0], "r2": [0.0, 0.25],
                        "dm_p_rm": [np.nan, 0.001], "dm_p_linear": [0.5, 0.0002], "in_mcs": [False, True],
                        "in_mcs_te": [True, True], "te_bp": [5.0, 4.0], "te_rms": [7.0, 6.0],
                        "te_reduction": [0.0, 0.2], "dm_p_te_rm": [np.nan, 0.04]}, index=["RM", "GBM"])
    return acc


def test_accuracy_table_shows_bootstrap_intervals():
    t = PT.accuracy(_acc(), models=["RM", "GBM"], ci={"GBM": (0.02, 0.035)})
    assert "[2.0, 3.5]" in t and r"95\%" in t


def test_accuracy_table_can_describe_another_sample_and_add_the_tracking_error():
    t = PT.accuracy(_acc(), models=["RM", "GBM"], label="tab:midcap", caption="Less traded stocks",
                    sample_note="Stocks ranked 56 to 155.", with_te=True)
    assert r"\label{tab:midcap}" in t and r"\caption{Less traded stocks}" in t
    assert "Stocks ranked 56 to 155." in t and "TE red." in t
    assert any("20.0" in l for l in t.splitlines() if l.startswith("LightGBM"))
    # the tracking-error column replaces MAE and slicing loss, so the table keeps the main table's width
    assert "MAE" not in t.split(r"\midrule")[0] and "Slicing" not in t.split(r"\midrule")[0]
    assert all(l.count("&") == 7 for l in t.splitlines() if l.startswith(("LightGBM", "Rolling")))


def test_gradient_table_lists_groups_from_most_to_least_traded():
    gains = pd.DataFrame({"group": ["Ranks 1--25", "Ranks 26--55", "Ranks 56--100"],
                          "stocks": [25, 25, 26], "stock_days": [40000, 41000, 67000],
                          "Linear": [0.02, 0.025, 0.03], "GBM": [0.025, 0.03, 0.035]})
    t = PT.gradient(gains, models=["Linear", "GBM"])
    assert r"\label{tab:gradient}" in t
    lines = [l for l in t.splitlines() if l.startswith("Ranks")]
    assert len(lines) == 3 and lines[0].startswith("Ranks 1--25") and "3.5" in lines[2]
    assert "67{,}000" in lines[2]


def test_vwap_table_shows_median_and_90th_percentile_and_confidence_set():
    dist = {"RM": {"p50": 5.81, "p90": 27.43}, "GBM": {"p50": 5.58, "p90": 26.53}}
    t = PT.vwap(_acc(), models=["RM", "GBM"], dist=dist)
    assert "5.58" in t and "27.43" in t and "Median" in t and "MCS" in t


def test_closing_share_table_splits_plain_and_weekly_index_expiry_days():
    cs = pd.DataFrame({"ordinary": [0.18], "plain": [0.17], "weekly": [0.21], "expiry": [0.38]},
                      index=pd.Index([2019], name="year"))
    t = PT.closing_share(cs)
    assert "17.0" in t and "21.0" in t and "38.0" in t and "Weekly" in t


def test_settlement_table_reports_estimates_in_percentage_points():
    res = {k: {"beta": -0.0504, "se_stock": 0.0165, "p_stock": 0.0022, "p_twoway": 0.0009, "n": 1029}
           for k in ("did", "did_stacked", "did_2017_on", "did_level", "placebo")}
    t = PT.settlement(res)
    assert "$-$5.04" in t and "1.65" in t and "0.002" in t and "1{,}029" in t and "tab:settlement" in t
    assert "Placebo" in t


def test_variants_table_pairs_linear_and_tree_variants():
    v = {"GBM-1seed": {"r2_vs_rm": 0.027, "p_vs_ref": 0.0}, "Linear-no-market": {"r2_vs_rm": 0.02, "p_vs_ref": 0.01,
         "ref_r2_vs_rm": 0.0237}, "GBM-no-market": {"r2_vs_rm": 0.025, "p_vs_ref": 0.2},
         "Linear-by-stock": {"r2_vs_rm": 0.01, "p_vs_ref": 0.0001}, "GBM-by-stock": {"r2_vs_rm": 0.012, "p_vs_ref": 0.0}}
    t = PT.variants(v)
    assert t.index("All inputs") < t.index("Without the market profile") < t.index("One model per stock")
    assert "2.7" in t and "2.4" in t and "0.200" in t and "tab:variants" in t


def test_by_year_table_shows_the_rolling_means_own_error():
    idx = pd.MultiIndex.from_product([[2020, 2021], ["RM", "GBM"]], names=["year", "model"])
    by = pd.DataFrame({"r2": [0, 0.007, 0, 0.02], "dm_p_se": [np.nan, 0.28, np.nan, 0.004],
                       "dm_p_lin": [np.nan, 0.03, np.nan, 0.02], "rm_se": [6.36, 6.36, 6.653, 6.653],
                       "n": [10] * 4}, index=idx)
    t = PT.by_year(by, models=["GBM"])
    assert "6.36" in t and "6.65" in t and "RM MSE" in t


def test_day_type_note_says_expiry_days_use_paired_tests():
    t = PT.day_type(_by(["RM", "GBM"]), models=["RM", "GBM"])
    assert "paired" in t


def test_day_type_header_does_not_call_the_expiry_day_test_diebold_mariano():
    t = PT.day_type(_by(["RM", "GBM"]), models=["RM", "GBM"])
    assert "DM $p$" not in t and r"Gain (\%) & $p$ & Tracking error (bp) & $p$ \\" in t


def test_table_without_a_header_has_no_empty_header_row():
    t = PT.wrap([PT.row(["a", "1"])], None, "lr", "A caption", "tab:x", "A note.")
    assert r"\midrule" not in t and r"\toprule" "\n" r"a & 1 \\" in t


def _settings_res():
    tune = {"rm_window": 250, "rm_valid_mse": {str(w): 0.0 for w in (10, 20, 40, 60, 120, 250, 375, 500)},
            "ewma_halflife": 60, "ewma_valid_mse": {str(w): 0.0 for w in (10, 20, 40, 60, 120, 250)},
            "pool_weight": 0.9, "pool_valid_mse": {str(w): 0.0 for w in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)},
            "bdf_window": 60, "bdf_factors": 1, "bdf_min_present": 0.9,
            "bdf_valid_mse": {str(w): 0.0 for w in (20, 40, 60, 120, 250)},
            "linear_alpha": 10000.0, "linear_valid_mse": {str(a): 0.0 for a in (0.1, 1, 10, 100, 1e3, 1e4, 1e5)},
            "gbm": {"num_leaves": 7, "learning_rate": 0.03, "min_data_in_leaf": 300, "lambda_l2": 0.0,
                    "feature_fraction": 0.8}, "grid": [{}] * 36}
    lstm = {"best": {"hidden": 64, "dropout": 0.3, "lookback": 40}, "grid": [{}] * 12}
    env = {"software": {"python": "3.11.18", "lightgbm": "4.7.0", "torch": "2.11.0", "pandas": "2.3.3"},
           "cpu": "Intel(R) Core(TM) Ultra 9 185H", "gpu": "NVIDIA GeForce RTX 4070 Laptop GPU", "ram_gb": 31,
           "os": "Windows 11"}
    return {"tuning": tune, "tuning_lstm": lstm, "environment": env, "run_minutes": {"trees": 32.9, "lstm": 12.4}}


def test_settings_table_lists_every_chosen_setting_with_its_grid_and_the_machine():
    tex = PT.settings(_settings_res())
    assert r"\label{tab:settings}" in tex
    for text in ("250", "8 windows", "36 combinations", "12 combinations", "10$^{4}$", "64", "0.3", "40",
                 "Ultra 9 185H", "RTX 4070", "LightGBM 4.7.0", "33 minutes", "12 minutes", "7; 0.03; 300; 0"):
        assert text in tex, text
    res = _settings_res()
    res["run_minutes"]["lingbm_refit"] = 11.8
    assert "another 12 minutes" in PT.settings(res)
    body = tex.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
    for line in body.strip().splitlines():
        assert line.count("&") == 3, line


def test_event_time_table_lists_each_month_around_the_move_with_pre_and_post_means():
    ev = {str(k): v for k, v in zip(range(-6, 6), [-0.06, -0.09, -0.01, -0.11, -0.11, -0.07,
                                                     -0.16, -0.12, -0.10, -0.15, -0.05, -0.16])}
    tex = PT.event_time(ev)
    assert "label{tab:eventtime}" in tex and "ref{tab:settlement}" not in tex
    rows = [l for l in tex.splitlines() if l.lstrip("$-").split(" ")[0].isdigit() or l.startswith("$-$")]
    assert len(rows) == 12
    assert "Mean, months $-$6 to $-$1" in tex and "Mean, months 0 to 5" in tex
