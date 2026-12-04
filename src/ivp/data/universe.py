"""The stocks studied: the most traded NSE stocks of a year before the sample, among those with minute data."""
from __future__ import annotations

import pandas as pd


def select_universe(value: pd.Series, first_minute: pd.Series, n: int | None = 50,
                    start: str = "2016-01-31", rank_from: int = 1,
                    rank_to: int | None = None) -> tuple[list[str], pd.DataFrame]:
    """Walk down the ranking by traded value from rank `rank_from` and keep the first `n` symbols whose minute bars
    start by `start` (every such symbol up to rank `rank_to` when `n` is None). The report lists every symbol
    skipped before the last one chosen, with its rank and the reason."""
    ranked = value.sort_values(ascending=False)
    chosen, skipped = [], []
    for rank, sym in enumerate(ranked.index, start=1):
        if rank < rank_from:
            continue
        if (n is not None and len(chosen) == n) or (rank_to is not None and rank > rank_to):
            break
        first = first_minute.get(sym)
        if first is None or pd.isna(first):
            skipped.append({"rank": rank, "symbol": sym, "reason": "no minute data"})
        elif pd.Timestamp(first) > pd.Timestamp(start):
            skipped.append({"rank": rank, "symbol": sym, "reason": f"minute data starts {pd.Timestamp(first):%Y-%m}"})
        else:
            chosen.append(sym)
    report = pd.DataFrame(skipped, columns=["rank", "symbol", "reason"])
    report.attrs["note"] = (f"only {len(chosen)} of {n} symbols have minute data from {start}"
                            if n is not None and len(chosen) < n else "")
    return chosen, report
