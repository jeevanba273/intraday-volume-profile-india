"""Physical settlement and the expiry-day closing rush, stock by stock. The outcome is a stock's share of the day's
volume in 15:00-15:30 on a monthly expiry day minus its average share in 15:00-15:30 over its previous 15 other
kept days. Stocks moved to physical settlement in batches (data/settlement_phases.csv); on the expiry days from
January 2018 to September 2019, before the last batch moved and before the pandemic, the stocks that had moved are
compared with those that had not yet moved (stock and expiry-day fixed effects). Also: the gap between the two
groups by months relative to the move, and the same regression on a longer window and on the expiry-day share
alone. Output: results/eval/settlement.json."""
from __future__ import annotations

import json

import pandas as pd

from ivp import config as C
from ivp.evaluate import settlement as S

WINDOW = ("2018-01-01", "2019-09-30")
LONG = ("2017-01-01", "2019-09-30")


def main() -> None:
    panel = pd.read_parquet(C.ROOT / "data" / "derived" / "panel.parquet")
    cal = pd.read_parquet(C.ROOT / "data" / "derived" / "calendar.parquet")
    first = S.first_physical(C.ROOT / "data" / "settlement_phases.csv")
    ex = S.excess_closing_share(panel, cal)
    ex.to_parquet(C.ROOT / "results" / "eval" / "settlement_panel.parquet")

    def sub(a, b):
        return ex[(ex["date"] >= a) & (ex["date"] <= b)]

    main_ = S.did(sub(*WINDOW), first)
    longer = S.did(sub(*LONG), first)
    level = S.did(sub(*WINDOW).assign(y=lambda d: d["close_expiry"]), first)
    stacked = S.did_stacked(sub(*WINDOW), first, control_from=pd.Timestamp("2019-10-01"))
    placebo = S.placebo(sub(*WINDOW), first, months=6, control_from=pd.Timestamp("2019-10-01"))
    placebo_long = S.placebo(sub(*LONG), first, months=6, control_from=pd.Timestamp("2019-10-01"))
    w = sub(*WINDOW)
    w = w[w["symbol"].isin(first)]
    groups = {"moved_by_sep2019": sorted(s for s, f in first.items() if f < pd.Timestamp("2019-10-01")),
              "moved_oct2019": sorted(s for s, f in first.items() if f >= pd.Timestamp("2019-10-01"))}
    pre = w[[d < first[s] for s, d in zip(w["symbol"], w["date"])]]
    ev = S.event_time(ex, first, pd.Timestamp("2019-10-01"))
    out = {"window": WINDOW, "did": main_, "did_stacked": stacked, "placebo": placebo, "placebo_2017_on": placebo_long, "did_2017_on": longer, "did_level": level,
           "mean_y_before_move": float(pre["y"].mean()), "mean_close_expiry_before_move": float(
               pre["close_expiry"].mean()), "groups": {k: len(v) for k, v in groups.items()},
           "event_time": {int(k): float(v) for k, v in ev.items()}, "symbols": groups}
    (C.ROOT / "results" / "eval" / "settlement.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("did", "did_stacked", "placebo", "placebo_2017_on", "did_2017_on", "did_level", "mean_y_before_move", "groups",
                                          "event_time")}, indent=1))


if __name__ == "__main__":
    main()
