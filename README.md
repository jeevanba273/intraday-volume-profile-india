# Intraday volume profiles of Indian stocks

Research code on day-ahead forecasts of intraday trading volume for NSE stocks. It forecasts, the evening before, how the trading volume of 50 large NSE stocks will be spread over the next day's
15-minute bins, and measures the VWAP tracking error of execution schedules built from the forecasts. Models: rolling
means (with a separate curve for expiry days, an exponentially weighted version and one pooled across stocks), a static
form of the component model of Bialkowski, Darolles and Le Fol (2008), a ridge regression per bin, LightGBM and an
LSTM network pooled across stocks, refitted every year. It also studies the expiry-day closing volume around the move
of stock derivatives to physical settlement (2018-2019) and the NSE closing auction introduced in August 2026. A check
runs the same pipeline, with the same settings, on less traded stocks (ranks 56 to 155 by 2015 traded value).

## Data

- One-minute bars of NSE cash-market trades (licensed; not distributed). `data/manifest.json` lists the files used,
  with checksums. Set `IVP_MINUTE_DIRS` to folders holding one parquet file per symbol (columns
  `date, open, high, low, close, volume`).
- NSE daily cash and derivatives bhavcopies (downloaded by `scripts/02_calendar.py`).
- NSE closing-auction session files, one CSV per trading day from 3 August 2026 ("Closing Auction Session -
  Archives" on nseindia.com), placed in `data/raw/cas/`.
- `data/settlement_phases.csv`: the first physically settled expiry of each stock's derivatives, from NSE circulars
  NSE/FAOP/37594 (23 April 2018) and NSE/FAOP/39873 (4 January 2019).

## Running

Python 3.11 and the packages in `requirements.txt` (`pip install -e .`). Tests: `python -m pytest`.

| Stage | Script | Output |
|---|---|---|
| Universe (2015 traded-value ranks) | `01_universe.py` | `data/derived/universe.json` |
| Trading calendar and expiry days | `02_calendar.py` | `data/derived/calendar.parquet` |
| Bins, shares and filters | `03_build_panel.py` | `data/derived/panel.parquet` |
| Settings chosen on 2016-2019 | `04_tune.py`, `04c_tune_lstm.py`, `04b_long_window_check.py`, `04d_leaves_check.py` | `results/tuning*.json` |
| Feasibility check on 2020-2021 before the full run | `05_gate.py` | `results/gate.json` |
| Forecasts (yearly refits) | `06_forecasts.py`, `06b_variants.py` | `results/forecasts/` |
| Evaluation | `07_evaluate.py`, `07b_variants.py`, `08_auction.py`, `09_robustness.py` | `results/eval/` |
| Settlement batches, closing-half-hour minutes | `11_settlement.py`, `12_close_minutes.py` | `results/eval/` |
| Check on less traded stocks (see below) | `13_midcap.py` | `results/eval/midcap*.json`, `results/eval/gradient.parquet` |
| Tables, figures, numbers of the text | `10_tables_figures.py` | `paper/tables/`, `paper/figures/`, `paper/numbers.tex` |

Run the scripts from the repository root with `PYTHONPATH=src`. `IVP_CONFIG` names another configuration file
(default `configs/default.yaml`). `06_forecasts.py` takes the parts `bench`, `trees`,
`lstm` (all by default) and `lingbm`; the network uses a GPU when one is available.

`05_gate.py` compares LightGBM with the 20-day rolling mean and the component model on 2020-2021. The paper reports
its first run, made before the final settings were chosen: LightGBM with 15 leaves, learning rate 0.03, at least 100
observations per leaf and 480 rounds, on the inputs of that version. The script now reads the final settings from
`results/tuning.json`, so a rerun gives a different number.

### Check on less traded stocks

`docs/midcap_protocol.md`, written before the run, fixes the stocks, the models, the test period and the tables to
report. In a second copy of the repository (by default `../midcap-run`), copy in the main run's
`results/tuning.json`, `results/tuning_lstm.json` and, from `data/derived/`, `calendar.parquet`, `expiry_rows*.parquet`
and `bhav_volume_2026.parquet`, then run `01_universe.py`,
`03_build_panel.py`, `06_forecasts.py` and `07_evaluate.py` with `IVP_CONFIG=configs/midcap.yaml`, which keeps every
setting and changes only the stocks and the end of the test period. Back in the main copy, `13_midcap.py [path]`
collects the results, and `10_tables_figures.py` adds the tables. `data/manifest_midcap.json` lists the minute-bar
files of the check with checksums.

## License

MIT (see `LICENSE`).
