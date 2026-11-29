import json

import numpy as np
import pandas as pd
import pytest

from datasage.exploration import MAX_RELATIONSHIP_COLUMNS, describe_dataset
from datasage.profiling import profile_dataset


def test_distributions_and_relationships_use_finite_paired_rows():
    frame = pd.DataFrame({
        "x": [1.0, 2.0, 3.0, np.inf, np.nan],
        "y": [8.0, 6.0, 4.0, 2.0, 0.0],
        "constant": [7, 7, 7, 7, 7],
        "group": ["retail", "retail", "enterprise", None, "retail"],
    })
    original = frame.copy()
    result = describe_dataset(frame, profile_dataset(frame))

    x, _, constant, group = result["columns"]
    assert (x["null_count"], x["nonfinite_count"], x["finite_count"]) == (1, 1, 3)
    assert x["quantiles"]["Median"] == 2
    assert sum(item["count"] for item in x["histogram"]) == 3
    assert constant["histogram"] == [{"start": 7.0, "end": 7.0, "count": 5}]
    assert group["frequencies"][0] == {"value": "retail", "count": 3}
    (pair,) = result["relationships"]["pairs"]
    assert (pair["left"], pair["right"], pair["paired_rows"]) == ("x", "y", 3)
    assert pair["pearson_r"] == pytest.approx(-1)
    pd.testing.assert_frame_equal(frame, original)
    json.dumps(result, allow_nan=False)


def test_relationship_scope_and_extreme_values_remain_bounded():
    frame = pd.DataFrame({
        f"x{index}": [-1.7e308, 0.0, 1.7e308]
        for index in range(MAX_RELATIONSHIP_COLUMNS + 1)
    })
    result = describe_dataset(frame, profile_dataset(frame))
    relationships = result["relationships"]
    assert len(relationships["examined_columns"]) == MAX_RELATIONSHIP_COLUMNS
    assert relationships["eligible_columns"] == MAX_RELATIONSHIP_COLUMNS + 1
    assert sum(item["count"] for item in result["columns"][0]["histogram"]) == 3
    assert relationships["pairs"][0]["pearson_r"] == pytest.approx(1)
    json.dumps(result, allow_nan=False)


def test_empty_and_small_overlap_columns():
    empty = pd.DataFrame({"empty": pd.Series(dtype=float)})
    assert describe_dataset(empty, profile_dataset(empty))["columns"][0]["finite_count"] == 0

    frame = pd.DataFrame({"x": [0, 1, 2, None], "y": [None, 1, 3, 4]})
    assert describe_dataset(frame, profile_dataset(frame))["relationships"]["pairs"] == []
