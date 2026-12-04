import numpy as np
import pandas as pd
import pytest

from ivp.evaluate import report as RP

IDX = pd.MultiIndex.from_tuples([("A", pd.Timestamp("2020-01-02")), ("A", pd.Timestamp("2020-01-03")),
                                 ("B", pd.Timestamp("2020-01-02"))], names=["symbol", "date"])


def test_model_losses_use_the_rows_every_model_forecasts():
    actual = pd.DataFrame([[0.6, 0.4], [0.5, 0.5], [0.3, 0.7]], index=IDX, columns=[0, 1])
    fcs = {"RM": pd.DataFrame([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]], index=IDX, columns=[0, 1]),
           "GBM": pd.DataFrame([[0.6, 0.4], [np.nan, np.nan], [0.3, 0.7]], index=IDX, columns=[0, 1])}
    vw = pd.DataFrame([[100.0, 110.0]] * 3, index=IDX, columns=[0, 1])
    dv = (actual * vw).sum(axis=1)
    out = RP.model_losses(actual, fcs, vw, dv)
    assert list(out.index) == [IDX[0], IDX[2]]                       # A's second day: GBM has no forecast
    assert out[("GBM", "se")].tolist() == [0.0, 0.0] and out[("GBM", "te_bp")].tolist() == pytest.approx([0.0, 0.0])
    assert out[("RM", "se")].iloc[0] == pytest.approx(100.0)


def test_gains_by_group_score_each_group_on_its_own_stock_days():
    actual = pd.DataFrame([[0.6, 0.4], [0.5, 0.5], [0.3, 0.7]], index=IDX, columns=[0, 1])
    fcs = {"RM": pd.DataFrame([[0.5, 0.5]] * 3, index=IDX, columns=[0, 1]),
           "GBM": pd.DataFrame([[0.6, 0.4], [0.5, 0.5], [0.5, 0.5]], index=IDX, columns=[0, 1])}
    out = RP.gains_by_group(actual, fcs, {"A": "liquid", "B": "illiquid"})
    # A: RM misses by 0.1 on day 1 only, GBM never misses -> gain 1; B: both miss by 0.2 -> gain 0
    assert out.loc[("liquid", "GBM"), "r2"] == pytest.approx(1.0)
    assert out.loc[("illiquid", "GBM"), "r2"] == pytest.approx(0.0)
    assert out.loc[("liquid", "RM"), "n"] == 2 and out.loc[("illiquid", "RM"), "n"] == 1


def test_rank_groups_split_by_rank_and_are_labelled_by_their_rank_range():
    ranks = {"A": 56, "B": 57, "C": 60, "D": 61, "E": 70, "F": 155, "G": 100}
    out = RP.rank_groups(ranks, 3)
    assert [g for g, _ in out] == ["Ranks 56--60", "Ranks 61--70", "Ranks 100--155"]
    assert out[0][1] == ["A", "B", "C"] and out[2][1] == ["G", "F"]


def test_group_gains_from_saved_losses():
    idx = pd.MultiIndex.from_tuples([("A", pd.Timestamp("2020-01-02")), ("B", pd.Timestamp("2020-01-02"))],
                                    names=["symbol", "date"])
    losses = pd.DataFrame({("RM", "se"): [4.0, 2.0], ("GBM", "se"): [3.0, 2.0]}, index=idx)
    g = RP.group_gains(losses, ["A"], ["GBM"])
    assert g == {"stocks": 1, "stock_days": 1, "GBM": pytest.approx(0.25)}


def _synthetic(n_days=300, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-01-01", periods=n_days)
    idx = pd.MultiIndex.from_product([["A", "B", "C"], days], names=["symbol", "date"])
    rm = rng.gamma(4.0, 1.0, len(idx))
    cols = {}
    for m, scale in (("RM", 1.0), ("BDF", 0.9), ("GBM", 0.5)):
        x = rm * scale * rng.uniform(0.9, 1.1, len(idx))
        for metric in ("se", "ae", "slicing", "te_bp"):
            cols[(m, metric)] = x
    return pd.DataFrame(cols, index=idx)


def test_accuracy_table_reports_r2_tests_and_the_confidence_set():
    t = RP.accuracy_table(_synthetic(), bench="RM", reps=300)
    assert t.loc["RM", "r2"] == pytest.approx(0.0) and t.loc["GBM", "r2"] == pytest.approx(0.5, abs=0.03)
    assert t.loc["GBM", "dm_p_rm"] < 0.01 and t.loc["GBM", "dm_stat_rm"] < 0
    assert t.loc["GBM", "dm_p_bdf"] < 0.01
    assert bool(t.loc["GBM", "in_mcs"]) and not bool(t.loc["RM", "in_mcs"])
    assert {"se", "ae", "slicing", "te_bp", "te_reduction"} <= set(t.columns)


def test_accuracy_table_tests_against_the_linear_model_when_present():
    L = _synthetic()
    for metric in ("se", "ae", "slicing", "te_bp"):
        L[("Linear", metric)] = L[("RM", metric)] * 0.8
    t = RP.accuracy_table(L, reps=200)
    assert t.loc["GBM", "dm_p_linear"] < 0.01 and np.isnan(t.loc["Linear", "dm_p_linear"])


def test_holm_correction_never_counts_more_stocks():
    L = _synthetic()
    raw = RP.per_stock_wins(L, bench="RM", metric="se")
    holm = RP.per_stock_wins(L, bench="RM", metric="se", holm=True)
    assert (holm <= raw).all() and holm["GBM"] == 3


def test_per_stock_wins_count_stocks_where_a_model_beats_the_benchmark():
    wins = RP.per_stock_wins(_synthetic(), bench="RM", metric="se")
    assert wins["GBM"] == 3 and wins["RM"] == 0


def test_closing_share_around_a_date_averages_the_expiries_before_and_after():
    rows = []
    days = pd.to_datetime(["2019-07-25", "2019-08-29", "2019-09-26", "2019-10-31", "2019-11-28", "2019-12-26"])
    for d, last in zip(days, [0.4, 0.4, 0.3, 0.2, 0.2, 0.1]):
        rows += [{"symbol": "A", "date": d, "bin": 0, "share": 1 - last, "regime": "main"},
                 {"symbol": "A", "date": d, "bin": 24, "share": last, "regime": "main"}]
    cal = pd.DataFrame({"expiry": True}, index=days)
    out = RP.closing_share_around(pd.DataFrame(rows), cal, "2019-10-01", n=2, bins=(24,))
    assert out["before"] == pytest.approx(0.35) and out["after"] == pytest.approx(0.2)
    assert out["before_dates"] == ["2019-08-29", "2019-09-26"] and out["after_dates"] == ["2019-10-31", "2019-11-28"]


def test_closing_share_around_also_averages_ordinary_days_in_the_same_windows():
    rows = []
    days = pd.to_datetime(["2019-08-29", "2019-09-10", "2019-09-26", "2019-10-31", "2019-11-12", "2019-11-28"])
    expiry = [True, False, True, True, False, True]
    for d, last in zip(days, [0.4, 0.15, 0.3, 0.2, 0.13, 0.2]):
        rows += [{"symbol": "A", "date": d, "bin": 0, "share": 1 - last, "regime": "main"},
                 {"symbol": "A", "date": d, "bin": 24, "share": last, "regime": "main"}]
    cal = pd.DataFrame({"expiry": expiry}, index=days)
    out = RP.closing_share_around(pd.DataFrame(rows), cal, "2019-10-01", n=2, bins=(24,))
    assert out["ordinary_before"] == pytest.approx(0.15) and out["ordinary_after"] == pytest.approx(0.13)


def test_closing_share_by_year_separates_expiry_and_ordinary_days():
    rows = []
    for d, ex, last in (("2016-01-28", True, 0.4), ("2016-01-27", False, 0.2), ("2021-01-28", True, 0.3)):
        for s in ("A", "B"):
            rows += [{"symbol": s, "date": pd.Timestamp(d), "bin": 0, "share": 1 - last, "regime": "main"},
                     {"symbol": s, "date": pd.Timestamp(d), "bin": 24, "share": last, "regime": "main"}]
    cal = pd.DataFrame({"expiry": [True, False, True]},
                       index=pd.to_datetime(["2016-01-28", "2016-01-27", "2021-01-28"]))
    out = RP.closing_share_by_year(pd.DataFrame(rows), cal, bins=(24,))
    assert out.loc[2016, "expiry"] == pytest.approx(0.4) and out.loc[2016, "ordinary"] == pytest.approx(0.2)
    assert out.loc[2021, "expiry"] == pytest.approx(0.3) and np.isnan(out.loc[2021, "ordinary"])


def test_closing_share_by_year_separates_weekly_index_expiry_days_from_plain_days():
    rows = []
    for d, last in (("2019-03-07", 0.3), ("2019-03-06", 0.2), ("2019-03-28", 0.4)):
        rows += [{"symbol": "A", "date": pd.Timestamp(d), "bin": 0, "share": 1 - last, "regime": "main"},
                 {"symbol": "A", "date": pd.Timestamp(d), "bin": 24, "share": last, "regime": "main"}]
    cal = pd.DataFrame({"expiry": [False, False, True], "index_expiry": [True, False, True]},
                       index=pd.to_datetime(["2019-03-07", "2019-03-06", "2019-03-28"]))
    out = RP.closing_share_by_year(pd.DataFrame(rows), cal, bins=(24,))
    assert list(out.columns) == ["ordinary", "plain", "weekly", "expiry"]
    assert out.loc[2019, "plain"] == pytest.approx(0.2) and out.loc[2019, "weekly"] == pytest.approx(0.3)
    assert out.loc[2019, "ordinary"] == pytest.approx(0.25) and out.loc[2019, "expiry"] == pytest.approx(0.4)


def test_model_losses_carry_the_signed_tracking_error():
    actual = pd.DataFrame([[0.6, 0.4], [0.5, 0.5], [0.3, 0.7]], index=IDX, columns=[0, 1])
    fcs = {"RM": pd.DataFrame([[0.5, 0.5]] * 3, index=IDX, columns=[0, 1])}
    vw = pd.DataFrame([[100.0, 110.0]] * 3, index=IDX, columns=[0, 1])
    out = RP.model_losses(actual, fcs, vw, (actual * vw).sum(axis=1))
    assert out[("RM", "te_signed_bp")].abs().tolist() == pytest.approx(out[("RM", "te_bp")].tolist())
    assert out[("RM", "te_signed_bp")].iloc[0] > 0                 # RM buys more of the dearer second bin


def test_accuracy_table_has_the_confidence_set_on_tracking_error_and_tests_against_gbm():
    L = _synthetic()
    L[("GBM", "te_bp")] = L[("RM", "te_bp")]                        # no gain in tracking error
    L[("BDF", "te_bp")] = L[("RM", "te_bp")] * 1.5                  # clearly worse
    t = RP.accuracy_table(L, reps=300)
    assert bool(t.loc["RM", "in_mcs_te"]) and bool(t.loc["GBM", "in_mcs_te"]) and not bool(t.loc["BDF", "in_mcs_te"])
    assert t.loc["BDF", "dm_p_gbm"] < 0.01 and np.isnan(t.loc["GBM", "dm_p_gbm"])


def test_swap_takes_the_closing_bins_from_one_forecast_and_the_rest_from_another():
    a = pd.DataFrame([[0.5, 0.3, 0.2]], index=IDX[:1], columns=[0, 1, 2])
    b = pd.DataFrame([[0.2, 0.2, 0.6]], index=IDX[:1], columns=[0, 1, 2])
    h = RP.swap_close(a, b, bins=(2,))
    assert h.iloc[0].tolist() == pytest.approx([0.5 * 0.4 / 0.8, 0.3 * 0.4 / 0.8, 0.6])
