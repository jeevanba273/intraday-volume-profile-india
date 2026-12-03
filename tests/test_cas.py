import pandas as pd
import pytest

from ivp.data import cas


def test_read_cas_handles_both_quantity_headers_bom_and_indian_digit_grouping(tmp_path):
    a = tmp_path / "Closing-Auction-Session-03-Dec-2026_20261203155229.csv"
    a.write_text('﻿SYMBOL,REFERENCE PRICE,FINAL PRICE,FINAL VOLUME,VALUE\n'
                 'RELIANCE,"1,335.70","1,335.70",2649313,3538687374.1\n'
                 'ITC,"400.00","-","10,59,053","-"\n', encoding="utf-8")
    b = tmp_path / "Closing-Auction-Session-_06-Aug-2026_20260807211035.csv"
    b.write_text('SYMBOL,REFERENCE PRICE,FINAL PRICE,FINAL QUANTITY,VALUE (₹ Crores)\n'
                 'INFY,"1,500.00","1,501.00","1,234",1.85\n', encoding="utf-8")
    x = cas.read_cas(a)
    assert list(x.columns) == ["symbol", "date", "auction_qty", "auction_price"]
    assert x["date"].iloc[0] == pd.Timestamp("2026-12-03")
    assert x.set_index("symbol")["auction_qty"].to_dict() == {"RELIANCE": 2649313, "ITC": 1059053}
    assert x.set_index("symbol")["auction_price"]["RELIANCE"] == pytest.approx(1335.70)
    assert pd.isna(x.set_index("symbol")["auction_price"]["ITC"])
    y = cas.read_cas(b)
    assert y["date"].iloc[0] == pd.Timestamp("2026-08-06") and y["auction_qty"].iloc[0] == 1234


def test_read_all_stacks_the_folder(tmp_path):
    for d in ("03-Dec-2026_1", "02-Dec-2026_2"):
        (tmp_path / f"Closing-Auction-Session-{d}.csv").write_text("SYMBOL,FINAL PRICE,FINAL VOLUME\nX,1,5\n")
    out = cas.read_all(tmp_path)
    assert sorted(out["date"].dt.day.tolist()) == [2, 3] and out["auction_qty"].sum() == 10


def test_read_all_refuses_a_stock_twice_on_one_day(tmp_path):
    for name in ("03-Dec-2026_1", "03-Dec-2026_2"):
        (tmp_path / f"Closing-Auction-Session-{name}.csv").write_text("SYMBOL,FINAL PRICE,FINAL VOLUME\nX,1,5\n")
    with pytest.raises(ValueError):
        cas.read_all(tmp_path)
