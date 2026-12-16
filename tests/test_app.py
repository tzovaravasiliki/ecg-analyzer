"""Smoke tests for the Streamlit app (skipped when streamlit is not installed)."""

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = "../app/streamlit_app.py"


@pytest.mark.slow
def test_app_runs_on_synthetic_and_sample_data() -> None:
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    labels = {m.label: m.value for m in at.metric}
    assert labels["Detector F1"] == "100.0 %"

    at.sidebar.radio[0].set_value("Sample CSV").run()
    assert not at.exception
    assert {m.label: m.value for m in at.metric}["Heart rate"] == "75 bpm"


@pytest.mark.slow
def test_app_live_mode() -> None:
    at = AppTest.from_file(APP, default_timeout=300).run()
    at.select_slider[0].set_value(10).run()
    at.button[0].click().run()
    assert not at.exception
