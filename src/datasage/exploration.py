"""Descriptive distributions and pairwise statistics for the analysis report."""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import pandas as pd

MAX_RELATIONSHIP_COLUMNS = 20
MIN_PAIRED_ROWS = 3


def _is_real_numeric(series: pd.Series) -> bool:
    return (pd.api.types.is_numeric_dtype(series)
            and not pd.api.types.is_bool_dtype(series)
            and not pd.api.types.is_complex_dtype(series))


def _histogram(values: np.ndarray) -> list[dict]:
    low, high = float(values.min()), float(values.max())
    if low == high:
        return [{"start": low, "end": high, "count": len(values)}]
    # Scale before computing edges so opposite-sign extremes do not overflow.
    scale = max(abs(low), abs(high))
    scaled = values / scale
    if float(scaled.min()) == float(scaled.max()):
        return [{"start": low, "end": high, "count": len(values)}]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        counts, edges = np.histogram(scaled, bins=10)
    return [
        {"start": float(start * scale), "end": float(end * scale), "count": int(count)}
        for start, end, count in zip(edges, edges[1:], counts)
    ]


def describe_dataset(frame: pd.DataFrame, profile: dict) -> dict:
    """Use observed values only and bound the number of pairwise calculations."""
    columns = []
    relationship_data = {}
    eligible = 0

    for position, facts in enumerate(profile["column_profiles"]):
        series = frame.iloc[:, position]
        item = dict(facts)
        columns.append(item)
        if not _is_real_numeric(series):
            if 0 < facts["unique_non_null"] <= 20:
                item["frequencies"] = [
                    {"value": str(value), "count": int(count)}
                    for value, count in series.value_counts(dropna=True).items() if count
                ]
            continue

        data = series.to_numpy(dtype=float, na_value=np.nan)
        finite = np.isfinite(data)
        values = data[finite]
        item["finite_count"] = len(values)
        item["nonfinite_count"] = facts["non_null_count"] - len(values)
        if not len(values):
            continue

        quantiles = np.quantile(values, [0, .25, .5, .75, 1], method="nearest")
        item["quantiles"] = dict(zip(
            ("Minimum", "25th percentile", "Median", "75th percentile", "Maximum"),
            map(float, quantiles),
        ))
        item["histogram"] = _histogram(values)
        low, high = sorted([quantiles[0], quantiles[-1]])
        if len(values) >= MIN_PAIRED_ROWS and low != high:
            eligible += 1
            if len(relationship_data) < MAX_RELATIONSHIP_COLUMNS:
                scale = max(abs(low), abs(high))
                scaled = np.where(finite, data, np.nan) / scale
                relationship_data[position] = scaled

    numeric = pd.DataFrame(relationship_data)
    correlations = numeric.corr(min_periods=MIN_PAIRED_ROWS)
    present = numeric.notna().to_numpy(dtype=float)
    overlap = present.T @ present
    pairs = []
    for left, right in combinations(range(len(numeric.columns)), 2):
        coefficient = float(correlations.iat[left, right])
        if math.isfinite(coefficient):
            pairs.append({
                "left": columns[numeric.columns[left]]["name"],
                "right": columns[numeric.columns[right]]["name"],
                "paired_rows": int(overlap[left, right]),
                "pearson_r": coefficient,
            })
    pairs.sort(key=lambda pair: -abs(pair["pearson_r"]))
    return {
        "columns": columns,
        "relationships": {
            "method": "pearson_pairwise_complete",
            "eligible_columns": eligible,
            "examined_columns": [columns[position]["name"] for position in numeric.columns],
            "minimum_paired_rows": MIN_PAIRED_ROWS,
            "pairs": pairs,
        },
    }
