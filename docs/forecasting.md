# Forecasting

## Fit a daily series

`Forecast.fit` learns a piecewise-linear trend, weekly or yearly Fourier
seasonality, and optional event effects from timestamped observations.
`Forecast.predict` estimates values for requested days and returns each
additive component. The module uses the March standard library.

Represent dates as UTC days since `1970-01-01`, within Gregorian years 1
through 9999. Fit at least two distinct days with finite values. Input rows may
be unsorted and may skip days. Use `Forecast.default_options()` for weekly
seasonality and a ridge penalty of `0.1`. Set `yearly_order` to enable yearly
seasonality and provide `changepoints` strictly inside the training span to
allow slope changes. Each named event lists historical and known future dates
and needs at least one occurrence in the observations.

Save this as `forecast-input.json` to extrapolate a simple daily trend:

```json
{
  "observations": [{"day": 0, "value": 100.0}, {"day": 1, "value": 110.0}],
  "days": [2, 3],
  "options": {"weekly_order": 0, "ridge": 0.0}
}
```

```sh
forge run --compiled examples/forecast_daily.march -- forecast-input.json
uv run --python 3.11 scripts/verify_forecast.py
```

The optional Python verifier compares March, Prophet, and a same-weekday
baseline on the same rolling 30-day holdouts from Prophet's pinned daily
page-view dataset. It reports mean absolute error and uses only observations
available by each cutoff for the baseline.

Across the 90 held-out days in the pinned example, mean absolute error was
`0.3861` for March, `0.3841` for Prophet 1.5.0, and `0.4769` for the same-weekday
baseline. These are errors in the dataset's log page-view units.

## Backtest daily data from CSV

Give the example a `ds,y` CSV with ISO dates, such as `2025-01-01`, and one
finite value per observed day.

```sh
forge --offline run --compiled examples/forecast_csv.march -- daily.csv
```

The JSON report compares last value, weekly seasonal naïve, exponential
smoothing with alpha `0.3`, and the default additive fit. Each method returns
a 14-day forecast, overall mean absolute error, and error by lead over
up to twelve recent 14-day windows with observed targets. A missing target
is skipped, and an unseen seasonal phase uses the latest observed value.
The report lists the candidate methods so you can choose from the results.

When a lead has at least four backtest errors, its forecast includes an
empirical 80% prediction band and the number of errors used. `interval_check` reports
coverage and average width on the newest usable window using only outcomes
available at that window's cutoff. For short histories the corresponding
scores or bands are `null`. Use `ForecastBacktest.evaluate` to change the
horizon, stride, history requirement, or candidate methods from March.

## Backtest and predict with one Forge task

```sh
forge --offline augur.forecast backtest backtest.json
forge --offline augur.forecast predict next-forecast.json
```

Use one request format for both commands. `predict` takes one entry in
`origins`. `backtest` takes one or more entries and evaluates them in cutoff
order. Any requested Chronos variant reuses the standard Forge Hub cache
or the directory supplied with `--cache-dir`.

```json
{
  "step_seconds": 3600,
  "horizon": 2,
  "origins": [{"cutoff": 7200, "start": 10800}],
  "observations": [
    {"at": 0, "available_at": 3600, "value": 100},
    {"at": 3600, "available_at": 7200, "value": 104},
    {"at": 10800, "available_at": 14400, "value": 110},
    {"at": 14400, "available_at": 18000, "value": 114}
  ],
  "covariates": [
    {"name": "grid", "at": 10800, "issued_at": 7000, "value": 108},
    {"name": "grid", "at": 14400, "issued_at": 7000, "value": 112}
  ],
  "models": ["last_value", "external:grid"]
}
```

Timestamps are integer Unix seconds on a UTC grid. Omit observations for
gaps. `available_at` defaults to the observation timestamp. Set it explicitly
when a value is published later. A cutoff uses observations timestamped
before it and available by it. For each named covariate and target time,
the task selects the most recent vintage issued by the cutoff. The optional
`start` defaults to the cutoff. The gap from cutoff to start and the delivery
horizon can total up to 1,024 steps. Set `include_gap_covariates` to `false`
to pass future covariates only for the delivery period. Models use up to
8,192 history steps.

The model names are `last_value`, `seasonal_naive`,
`exponential_smoothing`, `additive`, `chronos-2-small`, and
`chronos-2-small-with-covariates`. `seasonal_period` sets the number of steps
per season and defaults to a week when the cadence divides it. The additive
model uses elapsed time for its calendar terms. Chronos accepts up to seven
named numeric covariates.

Use `external:<name>` to score a supplied forecast and `bias:<name>` to
train a median error correction per delivery lead. A lead gets zero
correction until at least three earlier forecast errors were available by
the current cutoff. Include `training_origins` in a prediction request to
supply earlier historical windows for fitting the correction. In a backtest,
each earlier evaluation window also becomes eligible for subsequent cutoffs.

Backtests report MAE, mean pinball loss across P10/P50/P90, 80% interval
coverage and width, metrics by delivery lead, and process CPU and elapsed
time per fold. Interval metrics are null for point-only models. Prediction
returns timestamped forecasts. `ForecastSeries` owns the time grid and
information available at each cutoff. `ForecastReplay.run` accepts a model callback and
implements rolling replay, scoring, and local bias fitting. `ForecastModels` supplies the model adapters.

The optional replay command prepares the pinned page-view and Foretec
datasets and runs both cases through the offline Forge task. For these
historical fixtures, actuals are treated as available at interval end
because the dataset gives their delivery time. The electricity replay uses
the grid operator forecasts archived at the day-ahead cutoff. It uses
delivery-period future covariates to match the upstream reference replay.

```sh
forge augur.hf autogluon/chronos-2-small --fetch-only
uv run --python 3.11 scripts/replay_forecasts.py --fetch --verify
```

## Explore forecasts in Scroll

Install [Scroll](https://github.com/march-language/scroll) and open a notebook
with `forge notebook serve`. It runs the cells from the `augur` root with
this project's libraries and its pinned toolchain, wherever you start it.
Select **Restart & Run All** to run every cell.

- [Live forecast](../examples/scroll/forecast_live.scrollmd) loads the pinned
  daily page-view series, shows it as a table, and forecasts it with the
  model and horizon you pick. The chart shows history, the median and an 80%
  interval; a table backtests the baselines on rolling windows. Changing the
  model redraws the chart without re-running the backtest. Chronos-2 Small
  forecasts live when cells are compiled: set `MARCH_REPL_INTERP=0` in
  Scroll's **Env** and select **Restart & Run All** (this needs a March with
  march-language/march#1367). In the interpreter, Chronos cannot pass its
  FP32 weights to BLAS, so the notebook reads the forecast that
  `examples/forecast_chronos_csv.march` made instead.

  ```sh
  forge notebook serve examples/scroll/forecast_live.scrollmd
  ```

- [Daily backtest](../examples/scroll/daily_backtest.scrollmd) computes a weekly
  baseline and charts it against synthetic orders. It runs with no model or
  data downloads.

  ```sh
  forge notebook serve examples/scroll/daily_backtest.scrollmd
  ```

- [Electricity replay](../examples/scroll/electricity_replay.scrollmd) shows the
  replay report as a table and charts error by delivery lead for the grid
  operator, the weekly baseline and Chronos-2 Small. Controls choose the
  comparison and the lead window; changing one re-draws the chart without
  reading the report again. Run the replay commands above first to create
  `.models/forecast/replay/electricity-report.json`.

  ```sh
  forge notebook serve examples/scroll/electricity_replay.scrollmd
  ```

## Run a pinned Chronos-2 Small forecast

```sh
forge augur.hf autogluon/chronos-2-small --fetch-only
forge --offline augur.hf autogluon/chronos-2-small --input-json forecast.json
```

```json
{
  "history": [100.0, 104.0, null, 113.0, 116.0, 119.0],
  "horizon": 2,
  "covariates": [
    {"past": [0, 0, 0, 1, 1, 1], "future": [1, 0]}
  ]
}
```

Supply one target on a regular grid. Use `null` to retain the position of a
missing observation. Each optional numeric covariate aligns with the history
and horizon. The loader uses the latest 8192 history steps, supports 1 to
1024 forecast steps and up to seven covariates, and returns rows in P10, P50,
P90 order. From March, call `HuggingFace.load` with the same model ID and pass
the model inside `HuggingFace.Forecaster` to `Chronos2.predict`. Use
`float_nan()` for missing entries in the March API.

```sh
uv run --python 3.11 scripts/verify_chronos.py
uv run --python 3.11 scripts/benchmark_forecasting.py --fetch
uv run --offline --python 3.11 scripts/benchmark_forecasting.py
```

The optional verifier compares March against the upstream Chronos CPU pipeline
on the same offline checkpoint. The separate benchmark compares the two
upstream CPU references and runs the daily baselines through March. It checks
checkpoint and data hashes and reports mean absolute error of the P50 forecast, pinball loss, 80% interval coverage and width, and warm inference
time. `--fetch` populates the benchmark cache. Subsequent runs read it locally.

| Workload | Weekly naïve MAE | Chronos-2 Small MAE | Timestral-28M MAE |
| --- | ---: | ---: | ---: |
| Daily log page views | 0.369 | 0.330 | 0.311 |
| France electricity load, target only | 946 MW | 699 MW | 656 MW |
| France electricity load, with grid forecast | 946 MW | 697 MW | 664 MW |

The daily benchmark uses the same 12 cutoffs and 167 targets as the CSV
example. The electricity benchmark uses 672 quarters across seven complete
delivery days, with the target history cut off at the 11:30 Europe/Paris
gate. France's grid forecast is the previously issued `tso_cutoff`
series. Used directly, it scored 617 MW MAE. With it as a covariate, the
Chronos 80% interval covered 82% of quarters and averaged 3,481 MW wide,
compared with 74% coverage and 2,148 MW without the covariate.
[Foretec Energy Bench data (CC BY 4.0)](https://huggingface.co/datasets/ujohn33/foretec-energy-bench)

## Prototype Chronos on Metal

The optional [Chronos Metal benchmark](../examples/forecast_metal/README.md)
runs the encoder on the Apple GPU and compares forecast parity, warm
latency, and first-run graph cost against Accelerate.
