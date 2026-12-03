"""Long panel of the chosen stocks: kept days x 15-minute bins with volume, share and bin VWAP (stage 01's
universe, stage 02's calendar for the 2026 exchange volumes). Also the data checks: days kept and dropped, the
opening bar's volume, and the minute bars' volume against the exchange's daily total traded quantity in 2026
(before the closing auction the two should agree; after it the gap is the auction's share).
Outputs: data/derived/panel.parquet, data/manifest.json, results/data_summary.json."""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from ivp import config as C
from ivp import panel as P
from ivp.data import minute as M

OUT = C.ROOT / "data" / "derived"
RES = C.ROOT / "results"


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    cfg = C.load_config()
    dirs = [C.resolve(p) for p in C.minute_dirs(cfg)]
    symbols = json.loads((OUT / "universe.json").read_text())["symbols"]
    parts, files, opening, all_days = [], [], [], {}
    for s in symbols:
        bars = M.load_minutes(s, dirs)
        bars = bars[(bars["date"] >= cfg["sample"]["start"])
                    & (bars["date"] < pd.Timestamp(cfg["sample"]["auction_end"]) + pd.Timedelta(days=1))]
        all_days[s] = bars["date"].dt.normalize().nunique()
        p = P.build_stock(bars, cfg).assign(symbol=s)
        parts.append(p)
        hm = bars["date"].dt.strftime("%H:%M")
        first = bars[hm == "09:15"].set_index(bars.loc[hm == "09:15", "date"].dt.normalize())["volume"]
        nxt = bars[hm.between("09:16", "09:20")].groupby(bars.loc[hm.between("09:16", "09:20"), "date"]
                                                          .dt.normalize())["volume"].mean()
        opening.append((first / nxt).median())
        for d in dirs:
            for stem in {s, s.replace("&", "_")}:
                f = d / f"{stem}.parquet"
                if f.exists():
                    files.append({"file": f"{d.name}/{f.name}", "bytes": f.stat().st_size, "sha256": sha256(f)})
    panel = pd.concat(parts, ignore_index=True)
    panel.to_parquet(OUT / "panel.parquet")
    (C.ROOT / "data" / "manifest.json").write_text(json.dumps(files, indent=1) + "\n")

    days = panel.groupby(["symbol", "date"])[["regime", "day_volume"]].first().reset_index()
    kept = days.groupby("symbol").size()
    summary = {"stocks": len(symbols), "stock_days_kept": int(len(days)),
               "stock_days_dropped": int(sum(all_days.values()) - len(days)),
               "kept_by_regime": days["regime"].value_counts().to_dict(),
               "first": str(days["date"].min().date()), "last": str(days["date"].max().date()),
               "days_per_stock_min_median_max": [int(kept.min()), int(kept.median()), int(kept.max())],
               "median_opening_bar_vs_next_five": float(pd.Series(opening).median()),
               "mean_share_by_bin_main": panel[panel["regime"] == "main"].groupby("bin")["share"].mean().round(5)
               .tolist()}
    bhav = OUT / "bhav_volume_2026.parquet"
    if bhav.exists():
        b = pd.read_parquet(bhav).set_index(["symbol", "date"])["volume"]
        mv = days.set_index(["symbol", "date"])["day_volume"]
        r = P.reconcile(mv, b).reset_index()
        before = r[r["date"] < cfg["sample"]["auction_start"]]["ratio"]
        after = r[r["date"] >= cfg["sample"]["auction_start"]]["ratio"]
        summary["minute_to_exchange_volume_2026"] = {
            "before_auction_median": float(before.median()), "before_auction_p10_p90": before.quantile([.1, .9]).tolist(),
            "auction_period_median": float(after.median()), "auction_period_p10_p90": after.quantile([.1, .9]).tolist(),
            "stock_days_before": int(len(before)), "stock_days_after": int(len(after))}
    RES.mkdir(exist_ok=True)
    (RES / "data_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "mean_share_by_bin_main"}, indent=1))


if __name__ == "__main__":
    main()
