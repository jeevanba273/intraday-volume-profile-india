"""NSE daily bhavcopies (free archive files): URLs, reading, and the few fields this study needs. The URL and
reading functions follow the tested ones of the companion momentum study."""
from __future__ import annotations

import datetime as dt
import io
import zipfile

import pandas as pd

ARCHIVE = "https://nsearchives.nseindia.com"
UDIFF_START = dt.date(2024, 7, 8)
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/126.0 Safari/537.36", "Accept": "*/*"}


def _mon(d: dt.date) -> str:
    return d.strftime("%b").upper()


def fo_url(d: dt.date) -> str:
    if d >= UDIFF_START:
        return f"{ARCHIVE}/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    return f"{ARCHIVE}/content/historical/DERIVATIVES/{d:%Y}/{_mon(d)}/fo{d:%d}{_mon(d)}{d:%Y}bhav.csv.zip"


def cm_url(d: dt.date) -> str:
    if d >= UDIFF_START:
        return f"{ARCHIVE}/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    return f"{ARCHIVE}/content/historical/EQUITIES/{d:%Y}/{_mon(d)}/cm{d:%d}{_mon(d)}{d:%Y}bhav.csv.zip"


def missing_means_closed(day: dt.date, today: dt.date, grace_days: int = 2) -> bool:
    """A 404 from the archive marks a holiday only for days at least `grace_days` old: the files of the last
    sessions may not be published yet."""
    return (today - day).days > grace_days


def _read_lenient(raw: bytes) -> pd.DataFrame:
    lines = raw.decode("latin-1").splitlines()
    header = [h.strip() for h in lines[0].rstrip(",").split(",")]
    n, rows = len(header), []
    for line in lines[1:]:
        fields = line.rstrip(",").split(",")
        if len(fields) % n == 0:
            rows += [fields[i:i + n] for i in range(0, len(fields), n)]
    return pd.DataFrame(rows, columns=header)


def read_zip_csv(blob: bytes) -> pd.DataFrame:
    """The single CSV inside a bhavcopy zip, with stripped column names and no repeated header lines."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected one CSV in the archive, found {z.namelist()}")
        raw = z.read(names[0])
    try:
        df = pd.read_csv(io.BytesIO(raw), low_memory=False)
    except pd.errors.ParserError:
        df = _read_lenient(raw)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if not c.startswith("Unnamed")]]
    first = df.columns[0]
    return df[df[first].astype(str).str.strip() != first].reset_index(drop=True)


def _dates(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    four = pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")
    return four.fillna(pd.to_datetime(s, format="%d-%b-%y", errors="coerce"))


def file_date(blob: bytes) -> dt.date:
    df = read_zip_csv(blob)
    if "TradDt" in df.columns:
        vals = pd.to_datetime(df["TradDt"].astype(str).str.strip(), format="%Y-%m-%d")
    elif "TIMESTAMP" in df.columns:
        vals = _dates(df["TIMESTAMP"]).dropna()
    else:
        raise ValueError(f"no date column in {list(df.columns)}")
    days = vals.dt.date.unique()
    if len(days) != 1:
        raise ValueError(f"file holds several dates: {sorted(days)[:3]}")
    return days[0]


KIND = {"FUTSTK": "stock_future", "STF": "stock_future", "OPTIDX": "index_option", "IDO": "index_option"}


def parse_expiries(blob: bytes) -> pd.DataFrame:
    """Distinct (kind, symbol, expiry) of the stock futures and index options in an F&O bhavcopy."""
    d = read_zip_csv(blob)
    if "FinInstrmTp" in d.columns:
        out = pd.DataFrame({"kind": d["FinInstrmTp"].astype(str).str.strip().map(KIND), "symbol": d["TckrSymb"],
                            "expiry": pd.to_datetime(d["XpryDt"].astype(str).str.strip(), format="%Y-%m-%d",
                                                     errors="coerce")})
    else:
        out = pd.DataFrame({"kind": d["INSTRUMENT"].astype(str).str.strip().map(KIND), "symbol": d["SYMBOL"],
                            "expiry": _dates(d["EXPIRY_DT"])})
    out["symbol"] = out["symbol"].astype(str).str.strip()
    return out.dropna().drop_duplicates().reset_index(drop=True)


def parse_cash_volume(blob: bytes) -> pd.DataFrame:
    """Total traded quantity of each ordinary share (series EQ) in a cash bhavcopy (UDiFF format)."""
    d = read_zip_csv(blob)
    out = pd.DataFrame({"date": pd.to_datetime(d["TradDt"].astype(str).str.strip(), format="%Y-%m-%d"),
                        "symbol": d["TckrSymb"].astype(str).str.strip(), "series": d["SctySrs"].astype(str).str.strip(),
                        "volume": pd.to_numeric(d["TtlTradgVol"], errors="coerce").astype(float)})
    return out[out["series"] == "EQ"].drop(columns="series").reset_index(drop=True)
