import numpy as np
import pandas as pd
import pytest

from ivp.evaluate import vwap as V


def test_signed_tracking_error_is_the_schedule_price_minus_vwap():
    idx = pd.MultiIndex.from_tuples([("A", pd.Timestamp("2020-01-02"))], names=["symbol", "date"])
    p = pd.DataFrame([[100.0, 102.0]], index=idx, columns=[0, 1])
    actual_vwap = pd.Series([101.0], index=idx)             # equal volume in the two bins
    fc = pd.DataFrame([[0.25, 0.75]], index=idx, columns=[0, 1])
    s = V.tracking_error_signed_bp(fc, p, actual_vwap)
    assert s.iloc[0] == pytest.approx((101.5 - 101.0) / 101.0 * 1e4)
    assert V.tracking_error_bp(fc, p, actual_vwap).iloc[0] == pytest.approx(abs(s.iloc[0]))
