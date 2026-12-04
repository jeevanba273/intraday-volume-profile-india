"""Choose the stocks: the 50 most traded NSE stocks of 2015 (cash-market traded value, known before the sample
starts) among those with one-minute bars from January 2016; with rank_from/rank_to in the configuration (for example
configs/midcap.yaml, chosen with IVP_CONFIG), every such stock in that window of the 2015 ranking instead.
Output: data/derived/universe.json."""
from __future__ import annotations

import json

import pandas as pd
import pyarrow.parquet as pq

from ivp import config as C
from ivp.data import minute as M
from ivp.data import universe as U


def first_minutes(dirs) -> pd.Series:
    first = {}
    for d in dirs:
        for path in sorted(d.glob("*.parquet")):
            if "date" not in pq.read_schema(path).names:
                continue
            t = pd.to_datetime(pd.read_parquet(path, columns=["date"])["date"]).min()
            t = t.tz_convert("Asia/Kolkata").tz_localize(None) if t.tzinfo else t
            sym = M.symbol_of(path.stem)
            first[sym] = min(first.get(sym, t), t)
    return pd.Series(first)


def main() -> None:
    cfg = C.load_config()
    u = cfg["universe"]
    cash = pd.read_parquet(C.resolve(cfg["paths"]["cash_panel"]), columns=["date", "symbol", "value"])
    year = cash[cash["date"].dt.year == u["rank_year"]]
    value = year.groupby("symbol")["value"].sum()
    first = first_minutes([C.resolve(p) for p in C.minute_dirs(cfg)])
    chosen, report = U.select_universe(value, first, n=u.get("n"), start=u["minute_data_from"],
                                       rank_from=u.get("rank_from", 1), rank_to=u.get("rank_to"))
    rank = {s: int(r) for r, s in enumerate(value.sort_values(ascending=False).index, start=1)}
    out = {"rank_year": u["rank_year"], "n": u["n"], "symbols": chosen,
           "ranks": {s: rank[s] for s in chosen}, "skipped": report.to_dict("records"),
           "note": report.attrs["note"], "last_rank_used": max(rank[s] for s in chosen)}
    path = C.ROOT / "data" / "derived" / "universe.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("n", "last_rank_used", "skipped", "note")}, indent=1))


if __name__ == "__main__":
    main()
