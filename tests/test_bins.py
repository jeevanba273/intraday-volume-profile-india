import numpy as np
import pandas as pd
import pytest

from ivp import bins as B
from ivp import config as C

DAY = pd.Timestamp("2020-03-02")


def _bars(times, volume=1, high=2.0, low=1.0, close=1.5, day="2020-03-02"):
    t = pd.to_datetime([f"{day} {x}" for x in times])
    return pd.DataFrame({"date": t, "high": high, "low": low, "close": close, "volume": volume})


def _full_day(close="15:30", day="2020-03-02", skip=()):
    end = pd.Timestamp(f"{day} {close}")
    t = pd.date_range(f"{day} 09:15", end - pd.Timedelta(minutes=1), freq="min")
    t = [x for x in t if x.strftime("%H:%M") not in skip]
    return pd.DataFrame({"date": t, "high": 2.0, "low": 1.0, "close": 1.5, "volume": 10})


def test_bars_fall_in_the_bin_of_their_start_minute():
    f = B.bin_frame(_bars(["09:15", "09:29", "09:30", "15:29", "15:30", "15:31"]), close="15:30")
    assert f.loc[DAY, 0] == 2 and f.loc[DAY, 1] == 1 and f.loc[DAY, 24] == 1
    assert f.loc[DAY, "late_bars"] == 1 and f.loc[DAY, "bars"] == 4  # the 15:30 closing print is neither


def test_the_auction_regime_has_24_bins_ending_at_15_15():
    f = B.bin_frame(_bars(["09:15", "15:14"]), close="15:15")
    assert f.loc[DAY, 23] == 1 and 24 not in f.columns


def test_bin_vwap_is_the_volume_weighted_typical_price():
    b = pd.concat([_bars(["09:15"], volume=1, high=3.0, low=1.0, close=2.0),   # typical price 2
                   _bars(["09:16"], volume=3, high=6.0, low=2.0, close=4.0)])  # typical price 4
    f = B.bin_frame(b, close="15:30")
    assert f.loc[DAY, "vw_0"] == pytest.approx((1 * 2 + 3 * 4) / 4)
    assert np.isnan(f.loc[DAY, "vw_1"]) and f.loc[DAY, "day_vwap"] == pytest.approx(3.5)


def test_day_filter_keeps_a_normal_day():
    f = B.bin_frame(_full_day(), close="15:30")
    assert B.day_filter(f, minutes=375).all()


def test_day_filter_drops_sessions_with_bars_outside_hours_or_long_gaps():
    late = pd.concat([_full_day(day="2021-02-24"), _bars(["16:10"], day="2021-02-24")])   # extended session
    gap = _full_day(day="2021-02-25", skip=[f"11:{m:02d}" for m in range(0, 45)])           # 45-minute halt
    f = B.bin_frame(pd.concat([late, gap]), close="15:30")
    assert not B.day_filter(f, minutes=375).any()


def test_day_filter_drops_days_with_many_empty_bins():
    skip = [x.strftime("%H:%M") for x in pd.date_range("2020-03-02 09:15", "2020-03-02 10:44", freq="min")]
    sparse = _full_day(skip=[s for s in skip if not s.endswith(("0", "5"))])  # 6 bins keep only a few minutes
    thin = _full_day(day="2020-03-03", skip=skip)                              # 6 empty bins at the open
    f = B.bin_frame(pd.concat([sparse, thin]), close="15:30")
    keep = B.day_filter(f, minutes=375, min_fraction=0.5, max_gap=120)
    assert keep.tolist() == [True, False]


def test_day_filter_drops_weekend_sessions():
    f = B.bin_frame(pd.concat([_full_day(day="2024-01-19"), _full_day(day="2024-01-20")]), close="15:30")
    assert B.day_filter(f, minutes=375).tolist() == [True, False]   # 20 January 2024 was a Saturday


def test_shares_sum_to_one():
    f = B.bin_frame(_full_day(), close="15:30")
    s = B.shares(f[list(range(25))])
    assert s.sum(axis=1).tolist() == pytest.approx([1.0]) and s.iloc[0, 0] == pytest.approx(15 / 375)


def test_session_close_follows_the_regimes():
    cfg = C.load_config()
    assert B.session_close(pd.Timestamp("2026-07-31"), cfg) == "15:30"
    assert B.session_close(pd.Timestamp("2026-08-03"), cfg) == "15:15"
    assert B.session_close(pd.Timestamp("2026-12-07"), cfg) is None
    assert B.session_close(pd.Timestamp("2015-12-31"), cfg) is None
