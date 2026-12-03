"""Figures of the paper (print-safe: grey text and grid, one colour per series in a fixed order, direct legends)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INK2, GRID, AXIS = "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#7b5ea7", "#00b894", "#8a8a8a"]
MODEL = {"BDF": ("#7b5ea7", "-.", "Component model (BDF)"), "GBM": ("#257de0", "-", "LightGBM"),
         "LSTM": ("#f47230", "--", "LSTM network"), "RM-cal": ("#8a8a8a", ":", "Rolling mean, expiry days apart"),
         "Linear": ("#00b894", ":", "Linear (ridge)")}


def _style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.3, "legend.frameon": False,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})


def bin_labels(k: int) -> list[str]:
    return [f"{(555 + 15 * b) // 60:02d}:{(555 + 15 * b) % 60:02d}" for b in range(k)]


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _bins_axis(ax, k: int) -> None:
    ticks = list(range(0, k, 4))
    ax.set_xticks(ticks)
    ax.set_xticklabels([bin_labels(k)[t] for t in ticks])
    ax.set_xlabel("Start of the 15-minute bin")


def profile(a: pd.DataFrame, b: pd.DataFrame, path: Path) -> Path:
    """Average share of the day's volume by bin: (a) two day types, (b) before and after the closing auction."""
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=False)
    for ax, df, title in ((axes[0], a, "(a) Ordinary and expiry days"), (axes[1], b, "(b) Before and after the auction")):
        for col, c in zip(df.columns, SERIES):
            ax.plot(range(len(df)), 100 * df[col].to_numpy(), color=c, marker="o", ms=2.2, label=col)
        _bins_axis(ax, len(df))
        ax.set_title(title, loc="left")
        ax.legend(loc="upper center")
    axes[0].set_ylabel("Share of day volume (%)")
    return _save(fig, path)


def gain_by_bin(gain: pd.DataFrame, path: Path) -> Path:
    """Reduction of the mean squared error against the rolling mean, by bin, in per cent."""
    _style()
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    for m in gain.columns:
        c, ls, lab = MODEL[m]
        ax.plot(range(len(gain)), gain[m].to_numpy(), color=c, ls=ls, marker="o", ms=2.0, label=lab)
    ax.axhline(0, color=AXIS, lw=0.8)
    _bins_axis(ax, len(gain))
    ax.set_ylabel("MSE reduction vs rolling mean (%)")
    ax.legend(loc="best")
    return _save(fig, path)
