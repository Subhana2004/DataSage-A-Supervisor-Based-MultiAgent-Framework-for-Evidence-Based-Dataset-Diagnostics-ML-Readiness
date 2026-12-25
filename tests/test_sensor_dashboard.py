"""Exercise both modes when the optional dashboard dependencies are installed."""
from pathlib import Path

import pytest

from datasage import dashboard


def test_sensor_panel_in_public_demo(monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("DATASAGE_PUBLIC_DEMO", "1")
    app = testing.AppTest.from_file(str(Path(dashboard.__file__).resolve()), default_timeout=90).run()

    def click(label):
        next(b for b in app.button if label in b.label).click().run()
        assert not app.exception

    click("Explore sensor sample")
    next(box for box in app.checkbox if "Research mode" in box.label).check().run()
    click("Compare disruptions")
    assert any("sign test" in x.value for x in app.caption)
    assert any(table.value.shape[0] == 16 for table in app.dataframe)
    app.select_slider[0].set_value(30).run()
    assert not any(table.value.shape[0] == 16 for table in app.dataframe)
    next(box for box in app.checkbox if box.label == "Compare devices").check().run()
    click("Compare streams")
    assert any(table.value.shape[0] == 8 for table in app.dataframe)
    click("Explore sample dataset")
    assert not any(b.label == "Compare disruptions" for b in app.button)
    click("Run DataSage analysis")
    assert len(app.tabs) >= 5
