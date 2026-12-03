import numpy as np
import pandas as pd
import pytest

from ivp import config as C
from ivp import panel as P


def _day(day, close="15:30", px=100.0, volume=10):
    end = pd.Timestamp(f"{day} {close}")
    t = pd.date_range(f"{day} 09:15", end - pd.Timedelta(minutes=1), freq="min")
    return pd.DataFrame({"date": t, "high": px + 1, "low": px - 1, "close": px, "volume": volume})


def test_build_stock_marks_regimes_and_uses_24_bins_in_the_auction_period():
    bars = pd.concat([_day("2026-07-31"), _day("2026-08-03", close="15:15")])
    p = P.build_stock(bars, C.load_config())
    reg = p.groupby("date")["regime"].first()
    assert reg.to_dict() == {pd.Timestamp("2026-07-31"): "main", pd.Timestamp("2026-08-03"): "auction"}
    assert p.groupby("date")["bin"].max().tolist() == [24, 23]
    assert p.groupby("date")["share"].sum().tolist() == pytest.approx([1.0, 1.0])


def test_a_stock_still_trading_after_15_15_in_the_auction_period_keeps_the_old_session():
    bars = _day("2026-08-04")                       # trades to 15:29: not under the closing auction
    p = P.build_stock(bars, C.load_config())
    assert p["regime"].unique().tolist() == ["main"] and p["bin"].max() == 24


def test_abs_ret_uses_the_previous_kept_day_only():
    bad = _day("2020-03-03", px=50.0).iloc[:100]  # too few bars: dropped
    bars = pd.concat([_day("2020-03-02", px=100.0), bad, _day("2020-03-04", px=110.0)])
    p = P.build_stock(bars, C.load_config())
    r = p.groupby("date")["abs_ret"].first()
    assert list(r.index) == [pd.Timestamp("2020-03-02"), pd.Timestamp("2020-03-04")]
    assert np.isnan(r.iloc[0]) and r.iloc[1] == pytest.approx(np.log(110 / 100))


def test_to_wide_puts_bins_in_columns_by_symbol_and_date():
    bars = pd.concat([_day("2026-07-31"), _day("2026-08-03", close="15:15")])
    p = P.build_stock(bars, C.load_config()).assign(symbol="X")
    w = P.to_wide(p)
    assert w.shape == (2, 25) and np.isnan(w.loc[("X", pd.Timestamp("2026-08-03")), 24])
    assert w.index.names == ["symbol", "date"]


def test_reconcile_gives_the_minute_to_exchange_volume_ratio():
    idx = pd.MultiIndex.from_tuples([("X", pd.Timestamp("2026-08-03"))], names=["symbol", "date"])
    out = P.reconcile(pd.Series([90.0], index=idx), pd.Series([100.0], index=idx))
    assert out["ratio"].tolist() == [0.9]
