from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from datasage import workflow
from datasage.ingestion import load_dataset
from datasage.models import Evidence, Finding
from datasage.workflow import build_workflow


@pytest.mark.parametrize("extension, writer", [
    ("csv", "to_csv"),
    ("xlsx", "to_excel"),
    ("parquet", "to_parquet"),
])
def test_ingestion_fingerprint_matches_source_bytes(tmp_path: Path, extension, writer):
    path = tmp_path / f"sample.{extension}"
    expected = pd.DataFrame({"feature": [1, 2], "target": [0, 1]})
    getattr(expected, writer)(path, index=False)
    frame, metadata = load_dataset(path)
    pd.testing.assert_frame_equal(frame, expected)
    assert metadata.schema_ == {"feature": "int64", "target": "int64"}
    assert metadata.fingerprint == sha256(path.read_bytes()).hexdigest()


def test_unsupported_type_rejected(tmp_path: Path):
    path = tmp_path / "sample.txt"
    path.write_text("hello")
    with pytest.raises(ValueError, match="Unsupported"):
        load_dataset(path)


def test_finding_schema_requires_evidence():
    with pytest.raises(ValidationError):
        Finding(
            finding_id="MISS-001", agent="missingness", category="missing_data",
            title="Missing data", description="Example", severity="medium",
            confidence="high",
        )
    finding = Finding(
        finding_id="MISS-001", agent="missingness", category="missing_data",
        title="Missing data", description="Example",
        evidence=Evidence(method="count", metrics={"missing": 2}, sample_size=10),
        severity="medium", confidence="high",
    )
    assert finding.evidence.metrics["missing"] == 2


def test_supervisor_executes_profiling_and_validation(tmp_path: Path):
    path = tmp_path / "sample.csv"
    pd.DataFrame({"x": [1], "y": [0]}).to_csv(path, index=False)
    result = build_workflow().invoke({"dataset_path": str(path), "target_column": "y"})
    assert result["status"] == "report_complete"
    assert result["investigation_plan"] == ["profiling", "missingness", "anomaly", "distribution", "ml_risk", "validation", "reporting"]
    assert set(result["completed_agents"]) == {"profiling", "missingness", "anomaly", "distribution", "ml_risk", "validation", "reporting"}
    assert len(result["completed_agents"]) == 7
    assert result["dataset_metadata"]["rows"] == 1
    assert result["profiling_result"]["rows"] == 1
    assert "ml_risk" in result["completed_agents"]


def test_workflow_shares_one_snapshot_across_diagnostics(tmp_path: Path, monkeypatch):
    path = tmp_path / "changing.csv"
    original = b"feature,target\n1,0\n2,1\n"
    path.write_bytes(original)
    loads = 0

    def replace_source_after_load(source):
        nonlocal loads
        loads += 1
        dataset = load_dataset(source)
        path.write_bytes(b"unrelated\n99\n")
        return dataset

    monkeypatch.setattr(workflow, "load_dataset", replace_source_after_load)
    result = build_workflow().invoke({"dataset_path": str(path), "target_column": "target"})

    assert loads == 1
    assert result["dataset_metadata"]["fingerprint"] == sha256(original).hexdigest()
    assert result["profiling_result"]["rows"] == 2
    assert "ml_risk" in result["completed_agents"]
    assert result["status"] == "report_complete"
    assert "dataset_frame" not in result
