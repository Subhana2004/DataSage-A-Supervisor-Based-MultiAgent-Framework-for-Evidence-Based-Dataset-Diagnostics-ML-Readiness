# Sensor reliability experiments

In DataSage Studio, click **Explore sensor sample** then **Compare disruptions**.
Alternatively upload a supported file and open **Sensor reliability** under the preview.
The original **Run DataSage analysis** action works independently. No API key is needed.

A recognised timestamp name plus a sensor reading or device field suggests the panel.
Check the mapping and pick one device and measurement. Use the checkbox to override
the suggestion. Column names alone do not establish that a dataset comes from sensors.

Use dated timestamps, preferably ISO 8601, and convert sensor-specific missing codes
to null first. The panel orders the selected stream by time, assumes UTC for naive
timestamps and requires unique timestamps. At least 60% of intervals must equal the
most common interval and all others must be integer multiples of it. Missing rows are
counted only between the first and last timestamps. Empty or nonfinite readings in
existing rows are counted separately. Adjacent holes form one gap. Observed gaps
alone cannot establish packet loss, deliberate downsampling or any other cause.

## Experiment design

- Use the first 3,000 readings at most from the longest uninterrupted segment (earliest
  if tied). Require 120 readings. This ensures that hidden values have known answers.
  It also favours complete periods, which may differ from real outages.
- In time order, reserve 60% for training, 20% for validation and 20% for testing.
  Each evaluation block starts with three clean readings. The last reading is only a
  forecast target. The requested proportion applies to the remaining input positions,
  rounded to the nearest whole count, at least one.
- Each trial hides equal counts as random losses, a single contiguous outage,
  two-tick delays (same positions as random loss) or evenly spaced retained samples
  with random phase. Delayed data become available only on arrival. These are
  controlled availability scenarios, not measured network events.
- Fill each unavailable input at its deadline using the training mean, last reading,
  three-lag linear autoregression or the average outcome of the five closest
  three-reading histories in training. Linear predictions are clipped to the training
  range. Future observations are never used to fill earlier gaps.
- Forecast the next reading with the same selected model for all methods.
  Choose the method with lowest validation forecast RMSE for each scenario.
  Ties follow display order. Evaluate on separate later data using independent masks.
  The clean baseline uses all available inputs. Lower RMSE and MAE are better.
  R² is blank for constant test targets. Recovery MAE covers only hidden inputs.
  Forecast metrics pool all predictions across five trials. Trial RMSE SD describes
  sensitivity to mask placement, not uncertainty across different datasets.
- Download the aggregate CSV separately. It contains scores and run settings, without
  the original measurements. Record the column mapping and device alongside it to
  reproduce a particular stream. No file is automatically repaired.

## Reproduce the temperature study

Install the project per [dashboard setup](dashboard.md). From the repository root,
choose an unused output directory.

```sh
curl -fL https://archive.ics.uci.edu/static/public/360/air+quality.zip -o air-quality.zip
python examples/air_quality.py air-quality.zip --output reports/air-study
```

Source: [UCI Air Quality](https://archive.ics.uci.edu/dataset/360/air+quality),
De Vito, S. (2008), DOI 10.24432/C59K5F, CC BY 4.0.
The script parses the original date and time, uses temperature in °C, replaces
the -200 sentinel with null, and writes a two-column CSV for Studio plus scores
for all five rates. The original archive stays untouched.

In a reference run, 9,357 hourly rows contained 366 missing temperatures. The
longest complete segment had 1,778 readings from 1 October to 14 December 2004.
At nominal 20% loss (70 of 352 test inputs per trial, seed 42), keeping the
last reading gave the following one-hour-ahead forecast errors.

| Scenario | Forecast RMSE (°C) |
| --- | ---: |
| Clean | 0.870 |
| Random loss | 1.137 |
| One outage | 1.580 |

For this signal, model and window, a single outage gave about 39% higher RMSE
than randomly placed losses at the same count. This comparison keeps the
recovery method fixed. The validation-selected methods differed: autoregression
for random loss and the last reading for the outage. Other sensors, seasons and
loss patterns may produce different results.

## Multiple devices and model choices

The sample includes two devices. Select **Compare devices** for long tables or
**Compare measurement columns** with Single stream for wide tables. Choose two
to six streams. Pairwise counts cover only aligned grids on the common time span.
Runs are evaluated per stream, not pooled across devices. Scores may have different
units and cover different periods. Preserve the alias mapping separately. A stream
too short for benchmarking still contributes to the gap profile.

Choose linear AR (default), persistence (latest available or recovered reading),
or quadratic ridge (three standardised lags and their squares, centred, unit L2
penalty, clipped to the training range). Recovery is independent of forecast model.
At 20% in single-stream mode, **Research mode** runs 30 trials and shows a paired
bootstrap interval and sign test conditional on that stream. All other dashboard
runs use five trials. Offline linear interpolation uses future observations only
for a separate recovery MAE. It never enters selection or prediction.

See [the multi-dataset study](../research/README.md) for the reproducible evaluation.
