"""The Streamlit viewer renders the shipped regression example."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[2] / "app/streamlit_app.py"


def test_viewer_shows_the_rejected_regression():
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert app.title[0].value == "Evaluation gate: FAIL"
    assert len(app.expander) == 28
