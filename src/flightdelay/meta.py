"""Shared metadata and route lookup helpers for FastAPI and Streamlit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from flightdelay.predict.predictor import Predictor, UnknownAirportError
from flightdelay.schemas import AirlineInfo, MetaResponse, TestMetricsSummary

BTS_CARRIER_NAMES: dict[str, str] = {
    "AA": "American Airlines",
    "DL": "Delta Air Lines",
    "UA": "United Airlines",
    "WN": "Southwest Airlines",
    "B6": "JetBlue Airways",
    "AS": "Alaska Airlines",
    "NK": "Spirit Airlines",
    "F9": "Frontier Airlines",
    "G4": "Allegiant Air",
    "HA": "Hawaiian Airlines",
    "9E": "Endeavor Air",
    "MQ": "Envoy Air",
    "OH": "PSA Airlines",
    "OO": "SkyWest Airlines",
    "YX": "Republic Airways",
    "YV": "Mesa Airlines",
    "ZW": "Air Wisconsin",
    "QX": "Horizon Air",
    "C5": "CommuteAir",
    "EV": "ExpressJet Airlines",
    "CP": "Compass Airlines",
    "G7": "GoJet Airlines",
}


def build_meta(predictor: Predictor, artifacts_dir: Path) -> MetaResponse:
    """Build ``MetaResponse`` from a loaded ``Predictor`` and artifact JSONs."""
    train_cfg_path: Path = artifacts_dir / "train_config.json"
    metrics_path: Path = artifacts_dir / "metrics.json"

    train_cfg: dict[str, Any] = (
        json.loads(train_cfg_path.read_text(encoding="utf-8"))
        if train_cfg_path.exists()
        else {}
    )
    metrics_data: dict[str, Any] = (
        json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics_path.exists()
        else {}
    )

    airlines: list[AirlineInfo] = [
        AirlineInfo(code=code, name=BTS_CARRIER_NAMES.get(code, code))
        for code in predictor.lookups.get("airlines", [])
    ]
    airports: list[str] = list(predictor.lookups.get("airports", []))
    base_late_rate: float = float(predictor.lookups.get("global_late_rate", 0.0))

    test_block: dict[str, Any] = metrics_data.get("test", {})
    cal_method: str = str(
        metrics_data.get("calibration_decision", {}).get("chosen_method", "identity")
    )
    if cal_method == "isotonic" and "lightgbm_calibrated" in test_block:
        lgb_metrics: dict[str, Any] | None = test_block["lightgbm_calibrated"]
    else:
        lgb_metrics = test_block.get("lightgbm_raw") or test_block.get("lightgbm_calibrated")

    summary: TestMetricsSummary | None = (
        TestMetricsSummary(
            roc_auc=float(lgb_metrics["roc_auc"]),
            ece=float(lgb_metrics["ece"]),
            top_decile_lift=(
                float(lgb_metrics["top_decile_lift"])
                if "top_decile_lift" in lgb_metrics
                else None
            ),
        )
        if lgb_metrics is not None
        else None
    )

    split_dates: dict[str, Any] = train_cfg.get("split_dates", {})
    data_period: str | None = None
    if split_dates.get("train_start") and split_dates.get("test_end"):
        data_period = f"{split_dates['train_start']} to {split_dates['test_end']}"

    return MetaResponse(
        airlines=airlines,
        airports=airports,
        base_late_rate=base_late_rate,
        test_metrics_summary=summary,
        data_period=data_period,
    )


def destinations_for(predictor: Predictor, origin: str) -> list[str]:
    """Return sorted valid destination airport codes for ``origin``."""
    code: str = origin.strip().upper()
    if code not in predictor.lookups.get("airports", []):
        raise UnknownAirportError(f"Unknown origin airport code: {code!r}")

    dests: set[str] = set()
    for route_key in predictor.lookups.get("route_stats", {}):
        if "-" in route_key:
            orig, dest = route_key.split("-", 1)
            if orig == code:
                dests.add(dest)
    return sorted(dests)
