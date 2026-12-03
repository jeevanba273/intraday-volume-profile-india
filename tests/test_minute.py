import pandas as pd

from ivp.data import minute as M


def _bars(times, volume, tz=None):
    idx = pd.to_datetime(times)
    if tz:
        idx = idx.tz_localize(tz)
    return pd.DataFrame({"date": idx, "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": volume})


def test_load_minutes_converts_to_naive_ist_wall_clock(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _bars(["2020-01-01 03:45"], 10, tz="UTC").to_parquet(a / "X.parquet")  # 09:15 in India
    _bars(["2020-01-01 09:16"], 20).to_parquet(b / "X.parquet")  # naive: already Indian wall-clock time
    d = M.load_minutes("X", [a, b])
    assert d["date"].tolist() == list(pd.to_datetime(["2020-01-01 09:15", "2020-01-01 09:16"]))
    assert d["date"].dt.tz is None and list(d.columns) == ["date", "high", "low", "close", "volume"]


def test_load_minutes_keeps_ist_aware_times_unchanged(tmp_path):
    _bars(["2020-01-01 09:15"], 10, tz="Asia/Kolkata").to_parquet(tmp_path / "X.parquet")
    assert M.load_minutes("X", [tmp_path])["date"].tolist() == [pd.Timestamp("2020-01-01 09:15")]


def test_load_minutes_later_source_wins_on_duplicate_minutes(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _bars(["2020-01-01 09:15", "2020-01-01 09:16"], 10).to_parquet(a / "X.parquet")
    _bars(["2020-01-01 09:16", "2020-01-01 09:17"], 99).to_parquet(b / "X.parquet")
    d = M.load_minutes("X", [a, b])
    assert d["volume"].tolist() == [10, 99, 99] and d["date"].is_monotonic_increasing


def test_load_minutes_missing_symbol_gives_empty_frame(tmp_path):
    d = M.load_minutes("NOPE", [tmp_path, tmp_path / "missing"])
    assert d.empty and list(d.columns) == ["date", "high", "low", "close", "volume"]


def test_load_minutes_finds_files_that_write_the_ampersand_as_an_underscore(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _bars(["2020-01-01 09:15"], 10).to_parquet(a / "M_M.parquet")
    _bars(["2020-01-01 09:16"], 20).to_parquet(b / "M&M.parquet")
    assert M.load_minutes("M&M", [a, b])["volume"].tolist() == [10, 20]
    assert M.symbol_of("M_M") == "M&M" and M.symbol_of("BAJAJ-AUTO") == "BAJAJ-AUTO"
