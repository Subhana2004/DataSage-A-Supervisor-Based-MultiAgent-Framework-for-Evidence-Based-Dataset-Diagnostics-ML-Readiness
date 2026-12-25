# Does the pattern of missing readings affect forecasting?

[Read the research report](DataSage-study.pdf) · [Scores](scores.csv) · [Trials](trials.csv) · [Paired comparisons](contrasts.csv)

This computational study uses observed sensor readings and **simulated** missingness.
It does not identify the cause of actual gaps. No personal data, private uploads or
raw source archives are included. Derived results are provided with attribution to
the original UCI datasets under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Reproduce the study

Use Python 3.12 and the repo root. Reference versions: NumPy 2.5.5, pandas 3.1.2,
SciPy 1.18.1. Floating-point ties can change neighbour selection across platforms.

```sh
python -m pip install -e ".[dev,dashboard]" reportlab
mkdir -p data
curl -fL https://archive.ics.uci.edu/static/public/360/air+quality.zip -o data/air.zip
curl -fL https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip -o data/appliances.zip
curl -fL https://archive.ics.uci.edu/static/public/357/occupancy+detection.zip -o data/occupancy.zip
python examples/sensor_study.py data reports/reproduction
python examples/study_report.py reports/reproduction
python -m pytest -q
```

Use a new output folder each time. The study checks SHA-256 before parsing archives.
Read [the experiment guide](../docs/sensor-reliability.md) for the simulated arrival
rules, three-sample warm-up, split, training-only fitting and method selection.

## Sources and preparation

| UCI dataset | Signals | Preprocessing |
| --- | --- | --- |
| [Air Quality, De Vito](https://doi.org/10.24432/C59K5F) | T, RH | Hourly. Parse European decimals, discard undated footer, treat -200 as missing. |
| [Appliances Energy Prediction, Candanedo](https://doi.org/10.24432/C5VC8G) | T1, RH_1 | Ten-minute indoor measurements from the kitchen. |
| [Occupancy Detection, Candanedo](https://doi.org/10.24432/C5X01N) | Temperature, CO2 | Use datatraining.txt only. Round timestamps to the nearest minute after checking jitter is at most one second. |

For each signal we use the earliest longest complete run capped at 3,000 records.
Timestamps without offsets are treated as UTC for interval calculations, without
a claim about local time. The study evaluates six signals separately. Signals from
one building may be correlated. They are not independent replications.

## Reading the results

- **scores.csv** contains 1,440 rows. Six streams × five loss rates × four simulated
  schedules × three forecasting models × four online recovery methods. RMSE pools
  squared errors across trials before taking a square root. Offline interpolation
  uses both endpoints and is only a retrospective recovery reference.
- **trials.csv** contains 14,400 trial scores. For each stream, model, rate and
  schedule the Selected flag marks the method with lowest pooled validation RMSE.
  Compare its test score with Last reading in the same setting. The selection
  assumes a known scenario. It is not an online classifier of real network events.
- **contrasts.csv** holds 18 comparisons at nominal 20% loss. For each stream and
  model we hold recovery fixed at Last reading, pair trials by seed index and
  subtract random-loss RMSE from outage RMSE. The mean paired difference can differ
  from subtracting pooled RMSEs. Low/high are pointwise percentile bounds for the
  mean difference from 10,000 paired bootstrap resamples (seed 2027). The two-sided
  exact sign test addresses the frequency of positive vs negative differences
  excluding ties, with Holm adjustment over all 18 tests. It does not test the mean.
- Trials vary only mask placement (seed 42, separate validation and test streams).
  The 30 trials at 20% include the five earlier pilot trials. This is an expanded
  sensitivity check, not independent confirmation. Other rates use five trials and
  are exploratory. Results condition on the selected windows, model and masks.
  No population inference or causal claim about real networks follows.
