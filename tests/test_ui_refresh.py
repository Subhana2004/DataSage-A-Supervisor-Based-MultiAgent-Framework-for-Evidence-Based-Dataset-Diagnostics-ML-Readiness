"""Studio UI regression checks: synthetic onboarding and unchanged diagnostics."""
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest

from datasage.dashboard import analyze_upload, make_sample_csv
from datasage.ui_theme import STYLE


def test_synthetic_sample_is_valid_small_csv():
    raw = make_sample_csv()
    frame = pd.read_csv(BytesIO(raw))
    assert 0 < len(raw) < 2 * 1024 * 1024
    assert len(frame) == 80
    assert "churn" in frame.columns
    assert frame.isna().any().any()
    assert int(frame.duplicated().sum()) >= 1


def test_sample_runs_full_existing_workflow():
    report = analyze_upload(make_sample_csv(), "datasage_synthetic_customers.csv", "churn")
    assert report["report_version"] == "1.0"
    assert report["dataset_metadata"]["rows"] == 80
    assert any(
        finding["category"] == "target_proxy_candidate"
        for group in report["findings"].values()
        for finding in group
    )
    assert "follow_up_plan" in report
    assert "follow_up_investigations" in report


def test_theme_is_static_and_contains_responsive_rules():
    assert ".ds-hero" in STYLE
    assert "prefers-reduced-motion" in STYLE
    assert "max-width:780px" in STYLE



def test_studio_runs_sample_and_renders_analysis_tabs(monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("DATASAGE_PUBLIC_DEMO", "1")
    path = Path(__file__).resolve().parents[1] / "src" / "datasage" / "dashboard.py"
    app = testing.AppTest.from_file(str(path), default_timeout=15).run()
    assert not app.exception
    app.button(key="ds_load_sample").click().run()
    app.button(key="ds_run_analysis").click().run()
    assert not app.exception
    assert {"Columns", "Relationships", "Findings"} <= {tab.label for tab in app.tabs}
    assert any("100,000 rows" in caption.value for caption in app.caption)

    app.selectbox(key="ds_column").select_index(2).run()
    assert not app.exception
    assert any(item.label == "Distinct observed" for item in app.metric)

    app.selectbox(key="ds_relationship_column").select("days_active").run()
    assert not app.exception
    assert any("Pearson r" in table.value.columns for table in app.dataframe)
