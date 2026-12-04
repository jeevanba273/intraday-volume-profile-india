# Mid- and small-cap check: protocol (fixed before any forecast for these stocks was made)

Written on 4 December 2026, before running the pipeline on any of these stocks. Only data availability was looked
at before writing it (how many of the stocks have one-minute bars from January 2016); no forecast, loss or volume
share of these stocks had been computed.

## Question
Do the gains of the learning models over the rolling mean, found for the 50 most traded stocks of 2015, carry over
to less traded stocks, and do they grow or shrink with liquidity?

## Stocks
The NSE stocks ranked 56 to 155 by cash-market traded value in 2015, the 100 that follow the main sample's ranks
1 to 55, keeping every one with one-minute bars from January 2016 (78 by data availability). The ranking uses only
2015 data. The sample is limited to stocks still listed when the bars were downloaded, as the main sample is.

## What stays fixed
- Code: the pipeline of the main analysis, unchanged, run with configs/midcap.yaml.
- Settings: results/tuning.json and results/tuning_lstm.json of the main analysis (rolling-mean window, half-life,
  pooling weight, component-model window and factors, ridge penalty, LightGBM settings, network settings). Nothing
  is tuned on these stocks.
- Filters, bins, inputs and calendar: as in the main analysis.
- Models: rolling mean (RM), RM with expiry days apart, exponential mean, pooled mean, component model (BDF),
  linear (ridge by bin), LightGBM (five seeds), linear + trees, LSTM network (five seeds); refitted at each year end
  on all earlier days of these stocks.
- Test period: January 2020 to July 2026 (the closing-auction period is left out: stocks without derivatives did not
  move to the auction, so the session differs across these stocks).
- Evaluation: the gain in squared error over the rolling mean, its 95% moving-block bootstrap interval,
  Diebold-Mariano tests against the rolling mean and the linear model, and the VWAP tracking error, as in the main
  tables.

## What is reported
- One table in the main text with the same columns as the main accuracy table, for these stocks, whatever it shows.
- The gains by tercile of 2015 traded value within these stocks, next to the main sample, as a liquidity gradient.
- The share of stock-days dropped by the filters.
- If a model fails to run or a stock has too few valid days, that is reported, not repaired by changing settings.

## Interpretation fixed in advance
- Gains of the same sign and similar size: the main result is not specific to the largest stocks.
- Larger gains: the learning models help more where the rolling mean is noisier.
- No gain or losses: the result is a property of the most liquid stocks, and the paper says so.
