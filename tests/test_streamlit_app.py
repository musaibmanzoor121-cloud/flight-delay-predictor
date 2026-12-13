"""Streamlit AppTest suite using synthetic artifacts in tmp_path."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from tests.test_predict import _build_synthetic_artifacts

STREAMLIT_APP_PATH: Path = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def test_streamlit_app_origin_updates_dest_and_predicts(
    tmp_path: Path, monkeypatch: object
) -> None:
    """Verify app runs cleanly, changing origin updates dests, and Predict shows 3 reasons."""
    art_dir = _build_synthetic_artifacts(tmp_path)
    monkeypatch.setenv("ARTIFACTS_DIR", str(art_dir))  # type: ignore[attr-defined]

    at = AppTest.from_file(str(STREAMLIT_APP_PATH))
    at.run(timeout=15)
    assert not at.exception

    # Default origin is JFK -> valid dests = ["LAX"]
    origin_sb = at.selectbox(key="origin")
    dest_sb = at.selectbox(key="dest")
    assert list(dest_sb.options) == ["LAX"]

    # Switching origin to ATL updates destination options to ["ORD"]
    origin_sb.set_value("ATL").run(timeout=15)
    assert not at.exception
    assert list(at.selectbox(key="dest").options) == ["ORD"]

    # Click Predict -> renders probability metric and 3 reasons
    at.button[0].click().run(timeout=15)
    assert not at.exception
    assert len(at.metric) == 1
    assert at.metric[0].value.endswith("%")
    reason_lines = [m.value for m in at.markdown if m.value.startswith(("↑ ", "↓ "))]
    assert len(reason_lines) == 3


def test_streamlit_app_invalid_route_shows_friendly_error(
    tmp_path: Path, monkeypatch: object
) -> None:
    """Verify an invalid route displays a friendly st.error without uncaught exceptions."""
    art_dir = _build_synthetic_artifacts(tmp_path)
    monkeypatch.setenv("ARTIFACTS_DIR", str(art_dir))  # type: ignore[attr-defined]

    # Force destinations_for to return an invalid destination so Predict triggers UnknownRouteError
    with patch("flightdelay.meta.destinations_for", return_value=["ORD"]):
        at = AppTest.from_file(str(STREAMLIT_APP_PATH))
        at.run(timeout=15)
        assert not at.exception
        at.button[0].click().run(timeout=15)
        assert not at.exception
        assert any("No historical schedule data" in err.value for err in at.error)
