import numpy as np
import pandas as pd
import pytest

from ivp.models import lstm as M
from tests.test_features import _cal, _panel

DAYS = pd.bdate_range("2020-01-01", periods=40)


def test_sequences_hold_own_and_market_shares_of_the_previous_kept_days():
    p = _panel(days=DAYS)
    X_seq, X_day, y, keys = M.make_sequences(p, _cal(DAYS), lookback=5)
    w = p.set_index(["symbol", "date", "bin"])["share"].unstack("bin")
    k = w.shape[1]
    r = keys.index[(keys["symbol"] == "B") & (keys["date"] == DAYS[20])][0]
    assert X_seq.shape[2] == 2 * k
    assert X_seq[r, -1, :k] == pytest.approx(w.loc[("B", DAYS[19])].to_numpy())
    assert X_seq[r, 0, :k] == pytest.approx(w.loc[("B", DAYS[15])].to_numpy())
    assert X_seq[r, -1, k:] == pytest.approx(w.xs(DAYS[19], level="date").mean().to_numpy())
    assert y[r] == pytest.approx(w.loc[("B", DAYS[20])].to_numpy())
    assert keys["date"].is_monotonic_increasing and X_day.shape[1] == len(M.day_columns()) + 1
    assert M.day_columns()[-2:] == ["rel_logvol1", "abs_ret1"]


def test_own_shares_variant_keeps_the_original_inputs():
    p = _panel(days=DAYS)
    X_seq, X_day, y, keys = M.make_sequences(p, _cal(DAYS), lookback=5, full=False)
    assert X_seq.shape[2] == 3 and X_day.shape[1] == len(M.day_columns(full=False)) + 1
    assert M.day_columns(full=False) == M.CAL


def test_sequences_can_be_cut_to_the_first_bins_and_rescaled():
    p = _panel(days=DAYS, k=3)
    X_seq, X_day, y, keys = M.make_sequences(p, _cal(DAYS), lookback=5, n_bins=2)
    assert X_seq.shape[2] == 4 and y.shape[1] == 2
    assert X_seq[:, :, :2].sum(axis=2) == pytest.approx(1.0, abs=1e-6)
    assert X_seq[:, :, 2:].sum(axis=2) == pytest.approx(1.0, abs=1e-6)
    assert y.sum(axis=1) == pytest.approx(1.0, abs=1e-6)


def test_sequences_have_no_look_ahead():
    p = _panel(days=DAYS)
    changed = p.copy()
    m = changed["date"] == DAYS[30]
    changed.loc[m, "share"] = 0.5
    changed.loc[m, ["day_volume", "abs_ret"]] = [9e9, 0.5]
    a = M.make_sequences(p, _cal(DAYS), lookback=5)
    b = M.make_sequences(changed, _cal(DAYS), lookback=5)
    r = a[3].index[(a[3]["symbol"] == "A") & (a[3]["date"] == DAYS[30])][0]
    assert np.array_equal(a[0][r], b[0][r]) and np.array_equal(a[1][r], b[1][r])


def test_lstm_outputs_shares_and_training_reduces_the_loss():
    days = pd.bdate_range("2019-01-01", periods=160)
    expiry = {d: (i % 10 == 9) for i, d in enumerate(days)}
    p = _panel(symbols=("A", "B"), days=days, expiry_bump=3.0, expiry=expiry)
    X_seq, X_day, y, keys = M.make_sequences(p, _cal(days, expiry), lookback=5)
    model, hist = M.fit_lstm(X_seq, X_day, y, n_stocks=2, seed=0, epochs=30, device="cpu", patience=30,
                             hidden=16, dropout=0.0, return_history=True)
    out = M.predict_lstm(model, X_seq, X_day, device="cpu")
    assert out.shape == y.shape and out.sum(axis=1) == pytest.approx(1.0, abs=1e-5)
    assert hist[-1] < hist[0]
    col = M.day_columns().index("expiry")
    on = out[X_day[:, col] == 1, -1].mean()
    off = out[X_day[:, col] == 0, -1].mean()
    assert on > off
