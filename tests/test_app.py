"""Smoke test: the Streamlit app renders without exceptions (headless)."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_streamlit_app_runs():
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    assert any("Network Intrusion" in t.value for t in at.title)
