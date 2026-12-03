"""NSE's daily closing-auction files (one per trading day from 3 August 2026, from the exchange's archive page
'Closing Auction Session - Archives'): the quantity traded in each stock's closing auction and its price."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

QTY = ("FINAL VOLUME", "FINAL QUANTITY")
DATE = re.compile(r"(\d{2}-[A-Za-z]{3}-\d{4})")


def _number(s: pd.Series) -> pd.Series:
    """Numbers written with Indian digit grouping ('10,59,053'); '-' and blanks as missing."""
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip().replace({"-": None, "": None}),
                         errors="coerce")


def read_cas(path) -> pd.DataFrame:
    """One file: columns symbol, date (from the file name), auction_qty, auction_price."""
    path = Path(path)
    f = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    cols = {c.strip().upper(): c for c in f.columns}
    qty = next(cols[c] for c in QTY if c in cols)
    date = pd.Timestamp(DATE.search(path.name).group(1))
    return pd.DataFrame({"symbol": f[cols["SYMBOL"]].str.strip(), "date": date,
                         "auction_qty": _number(f[qty]).astype("Int64"),
                         "auction_price": _number(f[cols["FINAL PRICE"]]).astype(float)})


def read_all(folder) -> pd.DataFrame:
    """Every closing-auction file in `folder`, stacked."""
    files = sorted(Path(folder).glob("Closing-Auction-Session-*.csv"))
    out = pd.concat([read_cas(p) for p in files], ignore_index=True)
    dup = out.duplicated(["symbol", "date"])
    if dup.any():
        raise ValueError(f"{int(dup.sum())} stock-days appear more than once in the auction files")
    return out
