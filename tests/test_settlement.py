import numpy as np
import pandas as pd
import pytest

from ivp.evaluate import settlement as S


def _rows(symbol, date, last):
    return [{"symbol": symbol, "date": pd.Timestamp(date), "bin": 0, "share": 1 - last, "regime": "main"},
            {"symbol": symbol, "date": pd.Timestamp(date), "bin": 24, "share": last, "regime": "main"}]


def test_excess_closing_share_subtracts_the_mean_of_the_previous_ordinary_days():
    days = pd.bdate_range("2019-01-21", periods=5)            # expiry on the last day
    rows = []
    for d, last in zip(days, [0.10, 0.20, 0.30, 0.20, 0.50]):
        rows += _rows("A", d, last)
    cal = pd.DataFrame({"expiry": [False] * 4 + [True]}, index=days)
    out = S.excess_closing_share(pd.DataFrame(rows), cal, bins=(24,), pre_days=3)
    r = out.set_index(["symbol", "date"]).loc[("A", days[-1])]
    assert r["close_expiry"] == pytest.approx(0.5) and r["close_other"] == pytest.approx((0.2 + 0.3 + 0.2) / 3)
    assert r["y"] == pytest.approx(0.5 - 0.7 / 3)


def test_did_recovers_a_staggered_effect_with_stock_and_date_effects():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2018-01-25", periods=20, freq="MS") + pd.offsets.Day(24)
    first = {"A": pd.Timestamp("2018-07-01"), "B": pd.Timestamp("2019-01-01"), "C": pd.Timestamp("2030-01-01"),
             "D": pd.Timestamp("2030-01-01"), "E": pd.Timestamp("2030-01-01")}
    rows = []
    for i, s in enumerate(first):
        for j, d in enumerate(dates):
            treated = d >= first[s]
            rows.append({"symbol": s, "date": d, "y": 0.05 * i + 0.01 * j - 0.10 * treated + 0.001 * rng.normal()})
    res = S.did(pd.DataFrame(rows), first)
    assert res["beta"] == pytest.approx(-0.10, abs=0.005) and res["p_stock"] < 0.01
    assert res["treated_stocks"] == 2 and res["dates"] == 20 and res["n"] == 100


def test_first_physical_months_read_from_the_phase_file(tmp_path):
    f = tmp_path / "phases.csv"
    f.write_text("# comment\nsymbol,first_physical_expiry,listed_as\nX,2019-07,X\n")
    assert S.first_physical(f) == {"X": pd.Timestamp("2019-07-01")}


def test_stacked_did_compares_each_early_batch_only_with_the_last_batch():
    rng = np.random.default_rng(1)
    dates = pd.date_range("2018-01-25", periods=20, freq="MS") + pd.offsets.Day(24)
    first = {"A": pd.Timestamp("2018-07-01"), "B": pd.Timestamp("2019-01-01"), "C": pd.Timestamp("2030-01-01"),
             "D": pd.Timestamp("2030-01-01"), "E": pd.Timestamp("2030-01-01")}
    rows = []
    for i, s in enumerate(first):
        for j, d in enumerate(dates):
            treated = d >= first[s]
            # the effect grows with time since the move, which biases a pooled two-way regression
            k = (d.year - first[s].year) * 12 + d.month - first[s].month
            rows.append({"symbol": s, "date": d, "y": 0.05 * i + 0.01 * j - (0.05 + 0.01 * k) * treated
                         + 0.001 * rng.normal()})
    df = pd.DataFrame(rows)
    res = S.did_stacked(df, first, control_from=pd.Timestamp("2025-01-01"))
    assert res["cohorts"] == 2 and res["control_stocks"] == 3
    # one treated stock against three controls per stack: each stack's estimate is its mean effect over the treated
    # months, and OLS weights the stacks by the variance of the treatment indicator, T_pre * T_post / T here
    est, wts = [], []
    for s in ("A", "B"):
        k = [(d.year - first[s].year) * 12 + d.month - first[s].month for d in dates if d >= first[s]]
        est.append(np.mean([-(0.05 + 0.01 * x) for x in k]))
        wts.append((len(dates) - len(k)) * len(k) / len(dates))
    assert res["beta"] == pytest.approx(np.average(est, weights=wts), abs=0.002)


def test_placebo_moves_each_early_batch_back_and_drops_its_real_treated_days():
    dates = pd.date_range("2018-01-25", periods=20, freq="MS") + pd.offsets.Day(24)
    first = {"A": pd.Timestamp("2019-01-01"), "C": pd.Timestamp("2030-01-01"), "D": pd.Timestamp("2030-01-01")}
    rows = []
    for i, s in enumerate(first):
        for j, d in enumerate(dates):
            rows.append({"symbol": s, "date": d, "y": 0.05 * i + 0.01 * j - 0.10 * (d >= first[s])})
    res = S.placebo(pd.DataFrame(rows), first, months=6, control_from=pd.Timestamp("2025-01-01"))
    # A's real move (from January 2019) is dropped; its placebo move in July 2018 has no effect
    dropped = sum(d >= first["A"] for d in dates)                  # 25 January to 25 September 2019
    assert dropped == 9 and res["beta"] == pytest.approx(0.0, abs=1e-6) and res["n"] == 20 * 3 - dropped
