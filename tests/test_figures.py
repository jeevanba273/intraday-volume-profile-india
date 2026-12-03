import numpy as np
import pandas as pd

from ivp import figures as FG


def test_profile_figure_is_written(tmp_path):
    a = pd.DataFrame({"Ordinary days": np.full(25, 0.04), "Expiry days": np.full(25, 0.04)})
    b = pd.DataFrame({"January-July 2026": np.full(24, 1 / 24), "Closing auction": np.full(24, 1 / 24)})
    p = FG.profile(a, b, tmp_path / "profile.pdf")
    assert p.exists() and p.stat().st_size > 1000


def test_gain_by_bin_figure_is_written(tmp_path):
    g = pd.DataFrame({"BDF": np.linspace(0, 5, 25), "GBM": np.linspace(2, 8, 25), "LSTM": np.linspace(1, 6, 25)})
    p = FG.gain_by_bin(g, tmp_path / "gain.pdf")
    assert p.exists() and p.stat().st_size > 1000


def test_bin_labels_are_start_times():
    assert FG.bin_labels(25)[0] == "09:15" and FG.bin_labels(25)[-1] == "15:15" and FG.bin_labels(24)[-1] == "15:00"


def test_figure_legend_names_match_the_table_labels():
    from ivp import paper_tables as PT
    for m, (_, _, name) in FG.MODEL.items():
        if m in PT.LABEL and m != "RM-cal":
            assert name == PT.LABEL[m]
