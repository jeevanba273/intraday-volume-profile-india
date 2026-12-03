import numpy as np
import pandas as pd

from ivp.evaluate import tests as T


def test_nw_lags_rule():
    assert T.nw_lags(100) == 4 and T.nw_lags(1500) == 7 and T.nw_lags(10, h=5) == 4


def test_dm_test_sign_and_power():
    rng = np.random.default_rng(1)
    stat, p = T.dm_test(rng.normal(-0.05, 0.1, 300))  # model A loss lower than B on average
    assert stat < 0 and p < 0.01


def test_dm_test_degenerate_inputs():
    assert T.dm_test(np.zeros(50)) == (0.0, 1.0) and T.dm_test([1.0, 2.0]) == (0.0, 1.0)


def test_mcs_keeps_the_best_model_and_drops_a_clearly_worse_one():
    rng = np.random.default_rng(0)
    base = rng.normal(1.0, 0.1, 500)
    L = pd.DataFrame({"good": base, "close": base + 0.1 + rng.normal(0.0, 0.5, 500), "bad": base + 0.5})
    kept = T.mcs_losses(L, alpha=0.10, reps=500, seed=0)
    assert "good" in kept and "bad" not in kept


def test_block_bootstrap_of_a_ratio_collapses_when_the_ratio_is_constant():
    from ivp.evaluate import tests as T
    rng = np.random.default_rng(0)
    b = pd.Series(rng.uniform(1, 2, 300))
    daily = pd.DataFrame({"model": 0.9 * b, "bench": b})
    stat = lambda d: 1.0 - d["model"].sum() / d["bench"].sum()
    draws = T.block_bootstrap(daily, stat, block=20, reps=200, seed=1)
    assert len(draws) == 200 and np.allclose(draws, 0.1)


def test_block_bootstrap_interval_covers_the_estimate_and_is_reproducible():
    from ivp.evaluate import tests as T
    rng = np.random.default_rng(2)
    b = pd.Series(rng.uniform(1, 2, 400))
    daily = pd.DataFrame({"model": b * rng.uniform(0.8, 1.0, 400), "bench": b})
    stat = lambda d: 1.0 - d["model"].sum() / d["bench"].sum()
    lo, hi = T.interval(T.block_bootstrap(daily, stat, block=20, reps=500, seed=3))
    assert lo < stat(daily) < hi
    assert np.array_equal(T.block_bootstrap(daily, stat, 20, 50, 3), T.block_bootstrap(daily, stat, 20, 50, 3))
