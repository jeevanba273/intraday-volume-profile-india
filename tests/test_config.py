from pathlib import Path

from ivp import config as C


def test_default_config_has_the_sample_and_regimes():
    cfg = C.load_config()
    assert cfg["sample"]["start"] == "2016-01-01" and cfg["sample"]["main_end"] == "2026-07-31"
    assert [r["close"] for r in cfg["regimes"]] == ["15:30", "15:15"]


def test_minute_dirs_reads_the_environment_first(monkeypatch, tmp_path):
    monkeypatch.setenv("IVP_MINUTE_DIRS", f"{tmp_path / 'x'};{tmp_path / 'y'}")
    assert C.minute_dirs({"paths": {"minute_dirs": ["ignored"]}}) == [tmp_path / "x", tmp_path / "y"]


def test_config_file_can_be_chosen_by_the_environment(monkeypatch, tmp_path):
    alt = tmp_path / "alt.yaml"
    alt.write_text("universe: {rank_from: 56}\n")
    monkeypatch.setenv("IVP_CONFIG", str(alt))
    assert C.load_config()["universe"]["rank_from"] == 56
    monkeypatch.delenv("IVP_CONFIG")
    assert "rank_from" not in C.load_config()["universe"]


def test_minute_dirs_falls_back_to_the_config(monkeypatch):
    monkeypatch.delenv("IVP_MINUTE_DIRS", raising=False)
    assert C.minute_dirs({"paths": {"minute_dirs": ["a", "b"]}}) == [Path("a"), Path("b")]
