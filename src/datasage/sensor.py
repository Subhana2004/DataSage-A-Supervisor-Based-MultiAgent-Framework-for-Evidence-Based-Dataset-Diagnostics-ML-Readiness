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
MODELS = ("Linear AR", "Persistence", "Quadratic ridge")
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


def _model_errors(train, block, mask, delayed, models):
    """Replay the same arrivals once for all forecasting models and recoveries."""
    windows = np.lib.stride_tricks.sliding_window_view(train, LAGS + 1)
    x, y = windows[:, :-1], windows[:, -1]
    coef = np.linalg.lstsq(np.column_stack([x, np.ones(len(x))]), y, rcond=None)[0]
    low, high = train.min(), train.max()
    mean = train.mean()

    def neighbours(history):
        distances = ((x - history) ** 2).sum(axis=1)
        return y[np.argpartition(distances, 4)[:5]].mean()

    history = np.tile(block[:LAGS], (len(METHODS), 1))
    inputs = np.empty((len(mask), len(METHODS), LAGS))
    for i, lost in enumerate(mask):
        t = i + LAGS
        if delayed and i >= 2 and mask[i - 2]:
            history[:, -2] = block[t - 2]
        if lost:
            estimate = np.clip(history[2] @ coef[:-1] + coef[-1], low, high)
            current = [mean, history[1, -1], estimate, neighbours(history[3])]
        else:
            current = block[t]
        history[:, :-1] = history[:, 1:].copy()
        history[:, -1] = current
        inputs[i] = history

    errors = {}
    for model in models:
        if model == "Linear AR":
            forecast = np.clip(inputs @ coef[:-1] + coef[-1], low, high)
        elif model == "Persistence":
            forecast = inputs[:, :, -1]
        elif model == "Quadratic ridge":
            scale = train.std()

            def features(a):
                z = (a - mean) / scale
                return np.concatenate([z, z ** 2], axis=-1)

            design = features(x)
            offset = design.mean(axis=0)
            design -= offset
            weights = np.linalg.solve(design.T @ design + np.eye(2 * LAGS),
                                      design.T @ (y - y.mean()))
            forecast = np.clip((features(inputs) - offset) @ weights + y.mean(), low, high)
        else:
            raise ValueError("Unknown forecast model")
        errors[model] = forecast - block[LAGS + 1:, None]
    recovery = (inputs[:, :, -1] - block[LAGS:-1, None])[mask]
    return errors, recovery


def _trial(train, block, mask, delayed):
    errors, recovery = _model_errors(train, block, mask, delayed, MODELS[:1])
    return errors[MODELS[0]], recovery


def offline_mae(block, mask):
    """Retrospective interpolation between observed endpoints, never fed to forecasts."""
    actual = block[LAGS:-1]
    present = np.flatnonzero(~np.r_[False, mask, False])
    values = block[LAGS - 1:]
    filled = np.interp(np.flatnonzero(mask) + 1, present, values[present])
    return np.abs(filled - actual[mask]).mean()


def _evaluate(train, block, scenario, split, loss_pct, seed, repeats, models):
    n = len(block) - LAGS - 1
    count = max(1, round(n * loss_pct / 100))
    errors = {model: [] for model in models}
    recoveries, offline = [], []
    for trial in range(repeats):
        rng = np.random.default_rng([seed, split, trial])
        mask = loss_mask(n, count, scenario, rng)
        residuals, recovery = _model_errors(train, block, mask, scenario == "Delayed", models)
        for model in models:
            errors[model].append(residuals[model])
        recoveries.append(recovery)
        offline.append(offline_mae(block, mask))
    return {m: np.stack(e) for m, e in errors.items()}, np.stack(recoveries), np.mean(offline)


def experiment(window, loss_pct=20, seed=42, repeats=5, models=MODELS):
    """Return aggregate scores and paired trial errors for chronological evaluation."""
    data = np.asarray(window, dtype=float)
    if data.ndim != 1 or not MIN_RUN <= len(data) <= MAX_RUN or not np.isfinite(data).all():
        raise ValueError(f"Use {MIN_RUN}–{MAX_RUN} consecutive finite readings.")
    if not 5 <= loss_pct <= 50 or not 1 <= repeats <= 100:
        raise ValueError("Use 5–50% loss and 1–100 trials.")
    train, validation, test = np.split(data, [len(data) * 6 // 10, len(data) * 8 // 10])
    if np.ptp(train) == 0:
        raise ValueError("The training segment is constant. Choose a varying signal.")
    n = len(test) - LAGS - 1
    reference, _ = _model_errors(train, test, np.zeros(n, bool), False, models)
    variance = np.var(test[LAGS + 1:])
    rows, trials = [], []
    for scenario in SCENARIOS:
        val, _, _ = _evaluate(train, validation, scenario, 0, loss_pct, seed, repeats, models)
        errors, recovery, offline = _evaluate(train, test, scenario, 1, loss_pct, seed, repeats, models)
        for model in models:
            baseline = np.sqrt(np.mean(reference[model][:, 0] ** 2))
            val_rmse = np.sqrt(np.mean(val[model] ** 2, axis=(0, 1)))
            for j, method in enumerate(METHODS):
                e = errors[model][:, :, j]
                mse = np.mean(e ** 2)
                rmse = np.sqrt(np.mean(e ** 2, axis=1))
                info = {"Scenario": scenario, "Model": model, "Recovery": method,
                        "Selected": j == int(val_rmse.argmin()), "Loss %": loss_pct, "Seed": seed}
                trials.extend(dict(info, trial=i, rmse=v) for i, v in enumerate(rmse))
                rows.append({
                    **info, "Validation RMSE": val_rmse[j], "Forecast RMSE": np.sqrt(mse),
                    "Clean RMSE": baseline, "RMSE change": np.sqrt(mse) - baseline,
                    "Forecast MAE": np.abs(e).mean(),
                    "Forecast R²": 1 - mse / variance if variance else None,
                    "Recovery MAE": np.abs(recovery[:, :, j]).mean(),
                    "Offline interpolation MAE": offline,
                    "Trial RMSE SD": rmse.std(), "Unavailable": recovery.shape[1],
                    "Forecasts": n, "Trials": repeats,
                })
    return pd.DataFrame(rows), pd.DataFrame(trials)


def benchmark(window, loss_pct=20, seed=42, repeats=5, model=MODELS[0]):
    return experiment(window, loss_pct, seed, repeats, (model,))[0]
