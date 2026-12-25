"""Read-only, single-device sensor diagnostics and controlled loss experiments."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_RUN = 120
MAX_RUN = 3000
SCENARIOS = ("Random loss", "Outage", "Delayed", "Reduced sampling")
METHODS = ("Training mean", "Last reading", "Autoregression", "Nearest neighbours")
LAGS = 3


@dataclass
class Profile:
    interval: pd.Timedelta
    absent: int
    invalid: int
    gaps: int
    longest_gap: int
    window: pd.Series


def suggest(frame):
    """Suggest column mappings only. Cadence is verified after device selection."""
    names = {re.sub(r"[^a-z0-9]", "", str(c).lower()): c for c in frame}
    def match(keys):
        return next((names[k] for k in keys if k in names), None)

    time = match(["timestamp", "datetime", "recordedat", "sampletime", "time", "date"])
    device = match(["deviceid", "sensorid", "stationid", "device", "sensor", "station"])
    fields = [c for c in frame.select_dtypes(include="number") if c not in (time, device)]
    signal = match(["temperature", "temp", "humidity", "pressure", "pm25", "co2",
                    "reading", "measurement", "voltage", "heartrate", "rssi"])
    if signal in fields:
        fields.remove(signal)
        fields.insert(0, signal)
    return time, device, fields, bool(time is not None and fields and
                                     (device is not None or signal in fields))


def profile(frame, time, value):
    """Infer a regular grid without allocating a potentially enormous date range."""
    if time == value or len(frame) < 4:
        raise ValueError("Choose distinct columns with at least four rows.")
    if pd.api.types.is_numeric_dtype(frame[time]) or not pd.api.types.is_numeric_dtype(frame[value]):
        raise ValueError("Choose dated timestamps and numeric readings. Convert epoch values first.")
    if not pd.api.types.is_datetime64_any_dtype(frame[time]):
        first = str(frame[time].iloc[0])
        if not re.search(r"\d{4}[-/]?\d{1,2}[-/]?\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{4}", first):
            raise ValueError("Include a calendar date with each timestamp, e.g. 2025-01-01 12:00.")
    times = pd.to_datetime(frame[time], errors="coerce", utc=True)
    if times.isna().any() or times.duplicated().any():
        raise ValueError("Use valid, unique timestamps. Select one device at a time.")
    values = pd.to_numeric(frame[value], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    series = pd.Series(values, index=times).sort_index()
    delta = series.index[1:] - series.index[:-1]
    interval = pd.Series(delta).mode().iloc[0]
    if (delta == interval).mean() < .6 or ((delta % interval) != pd.Timedelta(0)).any():
        raise ValueError("No stable interval. Check the timestamp and device columns.")
    valid = np.flatnonzero(np.isfinite(series.to_numpy()))
    if not len(valid):
        raise ValueError("Select a numeric measurement with finite readings.")
    slots = np.asarray((series.index - series.index[0]) // interval)
    steps = np.diff(slots[valid])
    bounds = np.r_[0, np.flatnonzero(steps > 1) + 1, len(valid)]
    longest = np.diff(bounds).argmax()
    run = valid[bounds[longest]:bounds[longest + 1]]
    gaps = np.r_[slots[valid[0]], steps - 1, slots[-1] - slots[valid[-1]]]
    return Profile(interval, int(slots[-1]) + 1 - len(series), len(series) - len(valid),
                   int((gaps > 0).sum()), int(gaps.max()),
                   series.iloc[run[:MAX_RUN]].copy())


def loss_mask(n, count, scenario, rng):
    mask = np.zeros(n, dtype=bool)
    if scenario in ("Random loss", "Delayed"):
        mask[rng.choice(n, count, replace=False)] = True
    elif scenario == "Outage":
        start = int(rng.integers(n - count + 1))
        mask[start:start + count] = True
    elif scenario == "Reduced sampling":
        # Retain evenly spaced samples with a random phase.
        mask[:] = True
        mask[((np.arange(n - count) + rng.random()) * n / (n - count)).astype(int)] = False
    else:
        raise ValueError("Unknown disruption")
    return mask


def _trial(train, block, mask, delayed):
    """Recover x[t] at its deadline, then predict x[t+1] from available history."""
    windows = np.lib.stride_tricks.sliding_window_view(train, LAGS + 1)
    x, y = windows[:, :-1], windows[:, -1]
    coef = np.linalg.lstsq(np.column_stack([x, np.ones(len(x))]), y, rcond=None)[0]
    low, high = train.min(), train.max()

    def predict(history):
        return np.clip(history @ coef[:-1] + coef[-1], low, high)

    def neighbours(history):
        distances = ((x - history) ** 2).sum(axis=1)
        return y[np.argpartition(distances, 4)[:5]].mean()

    # One row per strategy. Delayed packets arrive two ticks after their deadline.
    history = np.tile(block[:LAGS], (len(METHODS), 1))
    estimates, forecasts = [], []
    for i, lost in enumerate(mask):
        t = i + LAGS
        if delayed and i >= 2 and mask[i - 2]:
            history[:, -2] = block[t - 2]
        if lost:
            current = [train.mean(), history[1, -1], predict(history[2]), neighbours(history[3])]
        else:
            current = block[t]
        history[:, :-1] = history[:, 1:].copy()
        history[:, -1] = current
        estimates.append(history[:, -1].copy())
        forecasts.append(predict(history))
    residual = np.asarray(forecasts) - block[LAGS + 1:, None]
    recovery = (np.asarray(estimates) - block[LAGS:-1, None])[mask]
    return residual, recovery


def benchmark(window, loss_pct=20, seed=42, repeats=5):
    """Select online recovery on validation forecasts, score on disjoint later data."""
    data = np.asarray(window, dtype=float)
    if data.ndim != 1 or not MIN_RUN <= len(data) <= MAX_RUN or not np.isfinite(data).all():
        raise ValueError(f"Use {MIN_RUN}–{MAX_RUN} consecutive finite readings.")
    if not 5 <= loss_pct <= 50 or not 1 <= repeats <= 20:
        raise ValueError("Use 5–50% loss and 1–20 trials.")
    train, validation, test = np.split(data, [len(data) * 6 // 10, len(data) * 8 // 10])
    if np.ptp(train) == 0:
        raise ValueError("The training segment is constant. Choose a varying signal.")
    n = len(test) - LAGS - 1
    reference, _ = _trial(train, test, np.zeros(n, bool), False)
    baseline = np.sqrt(np.mean(reference[:, 0] ** 2))
    variance = np.var(test[LAGS + 1:])
    rows = []
    for scenario in SCENARIOS:
        def evaluate(block, split):
            size = len(block) - LAGS - 1
            count = max(1, round(size * loss_pct / 100))
            trials = []
            for trial in range(repeats):
                rng = np.random.default_rng([seed, split, trial])
                mask = loss_mask(size, count, scenario, rng)
                trials.append(_trial(train, block, mask, scenario == "Delayed"))
            errors, recovery = zip(*trials)
            return np.stack(errors), np.stack(recovery)

        val, _ = evaluate(validation, 0)
        val_rmse = np.sqrt(np.mean(val ** 2, axis=(0, 1)))
        errors, recovery = evaluate(test, 1)
        for j, method in enumerate(METHODS):
            e = errors[:, :, j]
            mse = np.mean(e ** 2)
            rows.append({
                "Scenario": scenario, "Recovery": method,
                "Selected": j == int(val_rmse.argmin()),
                "Validation RMSE": val_rmse[j], "Forecast RMSE": np.sqrt(mse),
                "Clean RMSE": baseline, "RMSE change": np.sqrt(mse) - baseline,
                "Forecast MAE": np.abs(e).mean(),
                "Forecast R²": 1 - mse / variance if variance else None,
                "Recovery MAE": np.abs(recovery[:, :, j]).mean(),
                "Trial RMSE SD": np.sqrt(np.mean(e ** 2, axis=1)).std(),
                "Unavailable": recovery.shape[1], "Forecasts": n,
                "Loss %": loss_pct, "Seed": seed, "Trials": repeats,
            })
    return pd.DataFrame(rows)
