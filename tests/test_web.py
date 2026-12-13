"""Tests for static web assets, extended holidays, and 365-day date limit."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from flightdelay.features import build_features
from flightdelay.features.lookups import load_lookups
from scripts.extend_holidays import extend_holidays_in_lookups
from tests.test_api import _make_client
from tests.test_predict import _build_synthetic_artifacts

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
WEB_DIR: Path = REPO_ROOT / "web"


def test_web_static_files_and_required_ids(tmp_path: Path, monkeypatch: object) -> None:
    """Verify /, /styles.css, /app.js serve 200 OK, required IDs exist, and no innerHTML."""
    with _make_client(tmp_path, monkeypatch) as client:
        html_resp = client.get("/")
        assert html_resp.status_code == 200
        css_resp = client.get("/styles.css")
        assert css_resp.status_code == 200
        js_resp = client.get("/app.js")
        assert js_resp.status_code == 200

    html_text: str = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    for elem_id in ("airline", "origin", "dest", "date", "time", "predict", "result"):
        assert f'id="{elem_id}"' in html_text

    js_text: str = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    assert "innerHTML" not in js_text


def test_extend_holidays_2027_and_400_day_limit(tmp_path: Path, monkeypatch: object) -> None:
    """Verify 2027-01-01 gets days_to_nearest_holiday==0 and +400 days returns 422."""
    art_dir = _build_synthetic_artifacts(tmp_path)
    lookups_path: Path = art_dir / "lookups.json"
    before: dict[str, object] = json.loads(lookups_path.read_text(encoding="utf-8"))

    extend_holidays_in_lookups(lookups_path, start_year=2023, end_year=2032)
    after: dict[str, object] = load_lookups(lookups_path)

    for key in before:
        if key != "holidays":
            assert after[key] == before[key]

    df_2027 = pl.DataFrame(
        {
            "FlightDate": [date(2027, 1, 1)],
            "Reporting_Airline": ["AA"],
            "Origin": ["JFK"],
            "Dest": ["LAX"],
            "crs_dep_hour": [18],
            "crs_arr_hour": [23],
            "CRSElapsedTime": [360.0],
            "Distance": [2475.0],
        }
    )
    x_2027, _ = build_features(df_2027, after)
    assert int(x_2027["days_to_nearest_holiday"][0]) == 0

    far_future = (date.today() + timedelta(days=400)).isoformat()
    with _make_client(tmp_path / "api", monkeypatch) as client:
        resp = client.post(
            "/predict",
            json={
                "airline": "AA",
                "origin": "JFK",
                "dest": "LAX",
                "flight_date": far_future,
                "scheduled_dep_time": "18:30",
            },
        )
        assert resp.status_code == 422
        assert resp.json()["detail"]["code"] == "INVALID_DATE"
