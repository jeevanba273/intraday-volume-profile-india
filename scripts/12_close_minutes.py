"""Inside the closing half hour before the auction (main regime, kept stock-days): each minute's share of the volume
traded from 15:00 to 15:29, averaged over stock-days, on monthly expiry days and on other days, before and after the
move of all stock derivatives to physical settlement (October 2019 expiry). Whether the closing rush crowds into
the last minutes or spreads over the half hour whose VWAP set the closing price. Output:
results/eval/close_minutes.json."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ivp import config as C
from ivp.data import minute as M


def main() -> None:
    cfg = C.load_config()
    dirs = [C.resolve(p) for p in C.minute_dirs(cfg)]
    panel = pd.read_parquet(C.ROOT / "data" / "derived" / "panel.parquet")
    cal = pd.read_parquet(C.ROOT / "data" / "derived" / "calendar.parquet")
    kept = panel.loc[panel["regime"] == "main", ["symbol", "date"]].drop_duplicates()
    sums = {}
    for s, g in kept.groupby("symbol"):
        bars = M.load_minutes(s, dirs)
        t = bars["date"]
        m = bars[(t.dt.strftime("%H:%M") >= "15:00") & (t.dt.strftime("%H:%M") <= "15:29")].copy()
        m["day"] = m["date"].dt.normalize()
        m = m[m["day"].isin(set(g["date"]))]
        m["minute"] = m["date"].dt.minute
        w = m.pivot_table(index="day", columns="minute", values="volume", aggfunc="sum").reindex(columns=range(30))
        w = w.fillna(0.0)
        w = w[w.sum(axis=1) > 0]
        share = w.div(w.sum(axis=1), axis=0)
        exp = cal["expiry"].reindex(share.index).fillna(False).to_numpy(dtype=bool)
        after = (share.index >= pd.Timestamp("2019-10-01"))
        for key, rows in {("expiry", "before"): exp & ~after, ("expiry", "after"): exp & after,
                          ("other", "before"): ~exp & ~after, ("other", "after"): ~exp & after}.items():
            acc = sums.setdefault(key, [np.zeros(30), 0])
            acc[0] += share[rows].to_numpy().sum(axis=0)
            acc[1] += int(rows.sum())
        print(s, flush=True)
    out = {}
    for (day, period), (total, n) in sums.items():
        avg = total / n
        out[f"{day}|{period}"] = {"stock_days": n, "share_by_minute": avg.round(5).tolist(),
                                  "last_5_minutes": float(avg[25:].sum()), "first_15_minutes": float(avg[:15].sum())}
    (C.ROOT / "results" / "eval" / "close_minutes.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: {kk: v[kk] for kk in ("stock_days", "last_5_minutes", "first_15_minutes")}
                      for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
