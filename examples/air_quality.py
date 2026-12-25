"""Run the sensor study on the original UCI Air Quality archive."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from datasage.sensor import benchmark, profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original UCI air+quality.zip")
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    args = parser.parse_args()
    with ZipFile(args.archive) as archive, archive.open("AirQualityUCI.csv") as source:
        raw = pd.read_csv(source, sep=";", decimal=",").dropna(subset=["Date"])
    data = pd.DataFrame({
        "timestamp": pd.to_datetime(raw.Date + " " + raw.Time, format="%d/%m/%Y %H.%M.%S"),
        "temperature": raw["T"].mask(raw["T"] == -200),
    })
    info = profile(data, "timestamp", "temperature")
    results = pd.concat([benchmark(info.window, loss_pct=p) for p in (5, 10, 20, 30, 50)])
    args.output.mkdir(parents=True, exist_ok=False)
    data.to_csv(args.output / "temperature.csv", index=False)
    results.to_csv(args.output / "scores.csv", index=False)
    print(f"{len(data)} readings, {info.invalid} invalid, {len(info.window)} in study")
    print(info.window.index[0], "through", info.window.index[-1])
    print(results[results.Selected][["Loss %", "Scenario", "Recovery", "Forecast RMSE"]])


if __name__ == "__main__":
    main()
