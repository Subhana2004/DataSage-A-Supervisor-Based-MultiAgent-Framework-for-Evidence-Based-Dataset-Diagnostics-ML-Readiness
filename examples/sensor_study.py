"""Reproduce the multi-dataset study using local, checksum-verified UCI archives."""
import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from datasage.sensor import experiment, profile
from datasage.sensor_stats import contrasts

ARCHIVES = {
    "air": ("AirQualityUCI.csv", "d4a64013fb385288a8a48d9d193ca7079b2e1bbddf6f8d458feb8c08ab2b8a2a"),
    "appliances": ("energydata_complete.csv", "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a"),
    "occupancy": ("datatraining.txt", "4ae3f46aa98eedff564a9f6924d1635173e2fd2c816004342a9be93076d3a81a"),
}


def streams(folder):
    for name, (member, digest) in ARCHIVES.items():
        path = folder / (name + ".zip")
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected archive: {path}")
        with ZipFile(path) as archive, archive.open(member) as source:
            if name == "air":
                frame = pd.read_csv(source, sep=";", decimal=",").dropna(subset=["Date"])
                frame["date"] = pd.to_datetime(frame.Date + " " + frame.Time, format="%d/%m/%Y %H.%M.%S")
                fields = ["T", "RH"]
                frame[fields] = frame[fields].mask(frame[fields] == -200)
            elif name == "occupancy":
                frame = pd.read_csv(source, index_col=0)
                times = pd.to_datetime(frame.date)
                rounded = times.dt.round("min")
                if (times - rounded).abs().max() > pd.Timedelta(seconds=1):
                    raise ValueError("Unexpected timestamp jitter")
                frame["date"] = rounded
                fields = ["Temperature", "CO2"]
            else:
                frame = pd.read_csv(source)
                fields = ["T1", "RH_1"]
        for field in fields:
            yield f"{name}/{field}", profile(frame, "date", field)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    scores, trials = [], []
    for name, info in streams(args.archives):
        window = info.window
        print(name, len(window), window.index[0], window.index[-1], flush=True)
        for rate in (20, 5, 10, 30, 50):
            summary, detail = experiment(window, rate, seed=42, repeats=30 if rate == 20 else 5)
            scores.append(summary.assign(stream=name, start=window.index[0], end=window.index[-1],
                                         readings=len(window), seconds=info.interval.total_seconds()))
            trials.append(detail.assign(stream=name))
    pd.concat(scores).to_csv(args.output / "scores.csv", index=False)
    detail = pd.concat(trials, ignore_index=True)
    detail.to_csv(args.output / "trials.csv", index=False)
    contrasts(detail).to_csv(args.output / "contrasts.csv", index=False)


if __name__ == "__main__":
    main()
