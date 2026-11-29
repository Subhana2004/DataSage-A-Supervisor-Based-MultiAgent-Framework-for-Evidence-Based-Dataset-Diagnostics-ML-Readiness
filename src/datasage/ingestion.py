"""Read-only, bounded ingestion. The original dataset is never modified."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd

from datasage.models import DatasetMetadata

SUPPORTED = {".csv", ".xlsx", ".parquet"}
MAX_BYTES = 50 * 1024 * 1024
MAX_ROWS = 1_000_000
MAX_COLUMNS = 2_000


def load_dataset(
    path: str | Path, *, max_rows: int = MAX_ROWS, max_columns: int = MAX_COLUMNS,
) -> tuple[pd.DataFrame, DatasetMetadata]:
    source = Path(path)
    if not source.is_file():
        raise ValueError("Dataset file not found")
    if source.suffix.lower() not in SUPPORTED:
        raise ValueError("Unsupported dataset format")
    if source.stat().st_size > MAX_BYTES:
        raise ValueError("Dataset exceeds the 50 MiB ingestion limit")

    # Parse and hash the same bytes, even if the path changes during analysis.
    with source.open("rb") as handle:
        snapshot = handle.read(MAX_BYTES + 1)
    if len(snapshot) > MAX_BYTES:
        raise ValueError("Dataset exceeds the 50 MiB ingestion limit")

    suffix = source.suffix.lower()
    with BytesIO(snapshot) as data:
        if suffix == ".csv":
            frame = pd.read_csv(data, nrows=max_rows + 1)
        elif suffix == ".xlsx":
            frame = pd.read_excel(data, nrows=max_rows + 1)
        else:
            frame = pd.read_parquet(data)
    if len(frame) > max_rows or len(frame.columns) > max_columns:
        raise ValueError(f"Dataset exceeds the limit of {max_rows:,} rows and {max_columns:,} columns")

    metadata = DatasetMetadata(
        rows=len(frame),
        columns=len(frame.columns),
        schema={str(name): str(dtype) for name, dtype in frame.dtypes.items()},
        fingerprint=sha256(snapshot).hexdigest(),
    )
    return frame, metadata
