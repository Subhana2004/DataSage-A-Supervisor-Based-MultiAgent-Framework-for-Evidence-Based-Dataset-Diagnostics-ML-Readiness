from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from datasage.dashboard import make_sample_csv
from datasage.sensor import METHODS, SCENARIOS, _trial, benchmark, loss_mask, profile, suggest
from datasage.sensor_panel import sensor_sample


def sample():
    return pd.read_csv(BytesIO(sensor_sample()))


def test_routing_requires_sensor_evidence():
    ordinary = pd.read_csv(BytesIO(make_sample_csv()))
    ordinary["date"] = pd.date_range("2020-01-01", periods=len(ordinary))
    assert not suggest(ordinary)[-1]
    assert suggest(sample()) == ("timestamp", "sensor_id", ["temperature"], True)


def test_missing_slots_and_cells_are_distinct():
    frame = sample().sample(frac=1, random_state=1)
    original = frame.copy()
    p = profile(frame, "timestamp", "temperature")
    assert p.interval == pd.Timedelta(minutes=10)
    assert (p.absent, p.invalid, p.gaps, p.longest_gap) == (2, 4, 2, 4)
    assert len(p.window) == 616
    assert p.window.index.is_monotonic_increasing
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("bad", ["invalid", "duplicate", "jitter", "numeric"])
def test_rejects_bad_grids(bad):
    frame = sample()
    if bad == "numeric":
        frame.timestamp = np.arange(len(frame))
    else:
        frame.loc[1, "timestamp"] = {"invalid": "wrong", "duplicate": frame.timestamp[0],
                                     "jitter": "2025-01-01 00:10:03"}[bad]
    with pytest.raises(ValueError):
        profile(frame, "timestamp", "temperature")


def test_equal_loss_and_paired_delays():
    masks = {s: loss_mask(71, 14, s, np.random.default_rng(88)) for s in SCENARIOS}
    assert all(m.sum() == 14 for m in masks.values())
    assert np.array_equal(masks["Random loss"], masks["Delayed"])
    assert np.all(np.diff(np.flatnonzero(masks["Outage"])) == 1)


def test_future_target_does_not_change_forecast_and_delays_expire():
    train = np.sin(np.arange(200) * .1)
    block = train[:20].copy()
    mask = np.zeros(16, bool)
    mask[0] = True
    a, _ = _trial(train, block, mask, True)
    b, _ = _trial(train, block, mask, False)
    clean, _ = _trial(train, block, np.zeros_like(mask), False)
    np.testing.assert_allclose(a[:2], b[:2])
    np.testing.assert_allclose(a[2:], clean[2:])
    assert not np.allclose(b[2], clean[2])
    block[4] += 10
    changed, _ = _trial(train, block, mask, True)
    np.testing.assert_allclose(changed[0] + 10, a[0], atol=1e-12)


def test_selection_uses_validation_only():
    window = profile(sample(), "timestamp", "temperature").window
    result = benchmark(window, repeats=2)
    pd.testing.assert_frame_equal(result, benchmark(window, repeats=2))
    assert len(result) == len(METHODS) * len(SCENARIOS)
    assert result.Selected.sum() == len(SCENARIOS)
    assert result["Clean RMSE"].nunique() == 1
    altered = window.copy()
    altered.iloc[len(window) * 8 // 10:] += 10
    other = benchmark(altered, repeats=2)
    assert result.Selected.equals(other.Selected)
    assert not result["Forecast RMSE"].equals(other["Forecast RMSE"])


@pytest.mark.parametrize("data", [np.ones(180), np.arange(30), np.full(120, np.nan)])
def test_rejects_unsuitable_windows(data):
    with pytest.raises(ValueError):
        benchmark(data)
