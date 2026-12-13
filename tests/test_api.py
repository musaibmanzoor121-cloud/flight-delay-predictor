"""FastAPI integration tests using synthetic artifacts and TestClient."""

from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from flightdelay.features import FEATURE_COLUMNS
from tests.test_predict import _build_synthetic_artifacts


def _make_client(tmp_path: Path, monkeypatch: object) -> TestClient:
    """Create a TestClient backed by synthetic artifacts in tmp_path."""
    art_dir = _build_synthetic_artifacts(tmp_path)
    (art_dir / "metrics.json").write_text(
        json.dumps({"test": {"lightgbm_raw": {"roc_auc": 0.72, "ece": 0.025}}}),
        encoding="utf-8",
    )
    train_cfg = json.loads((art_dir / "train_config.json").read_text(encoding="utf-8"))
    train_cfg.update(
        {
            "trained_at_utc": "2026-12-13T00:00:00+00:00",
            "row_counts": {"train": 120, "test": 40},
            "split_dates": {"train_start": "2023-01-01", "test_end": "2023-03-31"},
        }
    )
    (art_dir / "train_config.json").write_text(json.dumps(train_cfg), encoding="utf-8")
    monkeypatch.setenv("ARTIFACTS_DIR", str(art_dir))  # type: ignore[attr-defined]

    from api.main import app

    return TestClient(app)


def test_health_meta_destinations_and_static_index(
    tmp_path: Path, monkeypatch: object
) -> None:
    """Verify /health, /meta, /destinations/{origin}, and static / index."""
    with _make_client(tmp_path, monkeypatch) as client:
        h = client.get("/health")
        assert h.status_code == 200
        h_json = h.json()
        assert h_json["status"] == "ok"
        assert h_json["n_training_rows"] == 120

        m = client.get("/meta")
        assert m.status_code == 200
        m_json = m.json()
        assert any(
            a["code"] == "AA" and a["name"] == "American Airlines"
            for a in m_json["airlines"]
        )
        assert "JFK" in m_json["airports"]
        assert m_json["test_metrics_summary"]["roc_auc"] == 0.72
        assert m_json["data_period"] == "2023-01-01 to 2023-03-31"

        dests = client.get("/destinations/JFK")
        assert dests.status_code == 200
        assert dests.json() == ["LAX"]

        bad_origin = client.get("/destinations/ZZZ")
        assert bad_origin.status_code == 422
        assert bad_origin.json()["detail"]["code"] == "UNKNOWN_AIRPORT"

        root = client.get("/")
        assert root.status_code == 200
        assert "Flight Delay Predictor" in root.text


def test_predict_happy_path_latency_and_error_codes(
    tmp_path: Path, monkeypatch: object
) -> None:
    """Verify /predict returns 3 themed reasons, <300ms warm latency, and 422 codes."""
    future_date = (date.today() + timedelta(days=15)).isoformat()
    with _make_client(tmp_path, monkeypatch) as client:
        payload = {
            "airline": "AA",
            "origin": "JFK",
            "dest": "LAX",
            "flight_date": future_date,
            "scheduled_dep_time": "18:30",
        }
        res = client.post("/predict", json=payload)
        assert res.status_code == 200
        body = res.json()
        assert 0.0 <= body["delay_probability"] <= 1.0
        assert body["risk_level"] in ("low", "moderate", "high")
        assert len(body["top_reasons"]) == 3

        strength_rank = {"large": 3, "moderate": 2, "small": 1}
        ranks = [strength_rank[r["strength"]] for r in body["top_reasons"]]
        assert ranks == sorted(ranks, reverse=True)
        for reason in body["top_reasons"]:
            assert "day_of_month" not in reason["text"]
            for feat in FEATURE_COLUMNS:
                assert feat not in reason["text"]

        t0 = time.perf_counter()
        warm = client.post("/predict", json=payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert warm.status_code == 200
        assert elapsed_ms < 300.0, f"Warm /predict took {elapsed_ms:.2f} ms"

        error_cases = [
            ({**payload, "airline": "ZZ"}, "UNKNOWN_AIRLINE"),
            ({**payload, "origin": "ZZZ"}, "UNKNOWN_AIRPORT"),
            ({**payload, "dest": "ORD"}, "UNKNOWN_ROUTE"),
            ({**payload, "flight_date": "2020-01-01"}, "INVALID_DATE"),
            ({**payload, "scheduled_dep_time": "25:99"}, "INVALID_TIME"),
        ]
        for bad_payload, expected_code in error_cases:
            err_res = client.post("/predict", json=bad_payload)
            assert err_res.status_code == 422
            assert err_res.json()["detail"]["code"] == expected_code
