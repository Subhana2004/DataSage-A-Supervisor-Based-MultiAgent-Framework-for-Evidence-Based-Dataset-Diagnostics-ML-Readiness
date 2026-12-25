from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from datasage.sensor import MODELS, experiment, offline_mae
from datasage.sensor_group import compare, compare_scores
from datasage.sensor_panel import sensor_sample
from datasage.sensor_stats import contrasts


def test_group_gaps_and_short_streams():
    df = pd.read_csv(BytesIO(sensor_sample(multiple=True)))
    streams = {name: (frame, "temperature") for name, frame in df.groupby("sensor_id")}
    streams["Short"] = (df.head(20), "temperature")
    group = compare(streams, "timestamp")
    assert group.overlap["Both missing"].tolist() == [4, 0, 0]  # rows 25, 26 and empty readings 102, 103
    assert group.overlap["Shared ticks"].tolist() == [720, 20, 20]
    result = compare_scores(group, 20, 1, MODELS[1])
    assert set(result.Stream) == {"A01", "B02"}
    assert len(result[result.Selected]) == 8


def test_unaligned_grids_and_stream_limits():
    df = pd.read_csv(BytesIO(sensor_sample()))
    shifted = df.assign(timestamp=pd.to_datetime(df.timestamp) + pd.Timedelta(seconds=1))
    group = compare({"a": (df, "temperature"), "b": (shifted, "temperature")}, "timestamp")
    assert group.overlap.empty
    with pytest.raises(ValueError):
        compare({}, "timestamp")


def test_interpolation_is_offline_only():
    block = np.arange(10, dtype=float)
    mask = np.ones(6, bool)
    assert offline_mae(block, mask) == 0
    block[-1] += 1
    assert offline_mae(block, mask) > 0


def test_selection_and_trial_consistency():
    a = np.sin(np.arange(180) / 6)
    scores, trials = experiment(a, repeats=3)
    assert len(scores) == 48
    assert scores.Selected.sum() == 12
    np.testing.assert_allclose(scores["Forecast RMSE"],
                               np.sqrt((trials.rmse.to_numpy().reshape(-1, 3) ** 2).mean(axis=1)))
    a[-30:] += 10
    changed, _ = experiment(a, repeats=3)
    pd.testing.assert_series_equal(changed.Selected, scores.Selected)
    assert set(scores.Model) == set(MODELS)


def test_sign_test_correction_and_unpaired_data():
    rows = [{"stream": "a", "Model": model, "Loss %": 20, "Recovery": "Last reading",
             "trial": i, "Scenario": scenario, "rmse": value}
            for model, outage in [("x", 2), ("y", 1)] for i in range(10)
            for scenario, value in [("Random loss", 1), ("Outage", outage)]]
    frame = pd.DataFrame(rows)
    result = contrasts(frame)
    assert list(result.holm_p) == [4/1024, 1.]
    assert list(result.low) == [1, 0]
    with pytest.raises(ValueError, match="Unpaired"):
        contrasts(frame.iloc[1:])
