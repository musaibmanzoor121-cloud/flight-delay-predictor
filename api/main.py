"""FastAPI service for the Flight Delay Predictor."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import (
    AirlineInfo,
    FlightInput,
    HealthResponse,
    MetaResponse,
    PredictionOutput,
    TestMetricsSummary,
)
from flightdelay.predict import (
    InvalidDepartureTimeError,
    InvalidFlightDateError,
    Predictor,
    UnknownAirlineError,
    UnknownAirportError,
    UnknownRouteError,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
WEB_DIR: Path = REPO_ROOT / "web"
MAX_REQUEST_BYTES: int = 16_384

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


def _resolve_artifacts_dir() -> Path:
    """Resolve runtime artifacts directory from ARTIFACTS_DIR env var."""
    raw: str = os.getenv("ARTIFACTS_DIR", str(REPO_ROOT / "artifacts"))
    path = Path(raw)
    return path if path.is_absolute() else (REPO_ROOT / path)


def _error_422(code: str, message: str) -> HTTPException:
    """Build a structured 422 HTTPException matching the API error contract."""
    return HTTPException(
        status_code=422,
        detail={"code": code, "message": message},
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load Predictor and artifact metadata once at startup."""
    artifacts_dir: Path = _resolve_artifacts_dir()
    predictor: Predictor = Predictor.load(artifacts_dir)

    train_cfg: dict[str, Any] = json.loads(
        (artifacts_dir / "train_config.json").read_text(encoding="utf-8")
    )
    metrics_path: Path = artifacts_dir / "metrics.json"
    metrics_data: dict[str, Any] = (
        json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    )

    # Pre-index valid destinations per origin from route_stats
    dests_by_origin: dict[str, list[str]] = {}
    for route_key in predictor.lookups.get("route_stats", {}):
        if "-" in route_key:
            orig, dest = route_key.split("-", 1)
            dests_by_origin.setdefault(orig, []).append(dest)
    for orig in dests_by_origin:
        dests_by_origin[orig].sort()

    app.state.predictor = predictor
    app.state.train_cfg = train_cfg
    app.state.metrics = metrics_data
    app.state.dests_by_origin = dests_by_origin
    yield


app = FastAPI(
    title="Flight Delay Predictor API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def limit_request_size(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Reject oversized HTTP request bodies."""
    content_length: str | None = request.headers.get("content-length")
    if content_length is not None and int(content_length) > MAX_REQUEST_BYTES:
        return JSONResponse(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            content={"detail": {"code": "PAYLOAD_TOO_LARGE", "message": "Request body too large"}},
        )
    return await call_next(request)


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Return service health and loaded model training metadata."""
    train_cfg: dict[str, Any] = request.app.state.train_cfg
    row_counts: dict[str, Any] = train_cfg.get("row_counts", {})
    n_train = row_counts.get("train")
    return HealthResponse(
        status="ok",
        model_trained_at=train_cfg.get("trained_at_utc"),
        n_training_rows=int(n_train) if n_train is not None else None,
    )


@app.get("/meta", response_model=MetaResponse)
def meta(request: Request) -> MetaResponse:
    """Return supported airlines, airports, base late rate, and test summary."""
    predictor: Predictor = request.app.state.predictor
    train_cfg: dict[str, Any] = request.app.state.train_cfg
    metrics_data: dict[str, Any] = request.app.state.metrics

    airlines: list[AirlineInfo] = [
        AirlineInfo(code=code, name=BTS_CARRIER_NAMES.get(code, code))
        for code in predictor.lookups.get("airlines", [])
    ]
    airports: list[str] = list(predictor.lookups.get("airports", []))
    base_late_rate: float = float(predictor.lookups.get("global_late_rate", 0.0))

    test_block: dict[str, Any] = metrics_data.get("test", {})
    lgb_metrics: dict[str, Any] | None = test_block.get("lightgbm_calibrated") or test_block.get(
        "lightgbm_raw"
    )
    summary: TestMetricsSummary | None = (
        TestMetricsSummary(
            roc_auc=float(lgb_metrics["roc_auc"]),
            ece=float(lgb_metrics["ece"]),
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


@app.get("/destinations/{origin}", response_model=list[str])
def destinations(origin: str, request: Request) -> list[str]:
    """Return valid destination airport codes for a given origin airport."""
    predictor: Predictor = request.app.state.predictor
    code: str = origin.strip().upper()
    if code not in predictor.lookups.get("airports", []):
        raise _error_422("UNKNOWN_AIRPORT", f"Unknown origin airport code: {code!r}")
    dests_map: dict[str, list[str]] = request.app.state.dests_by_origin
    return dests_map.get(code, [])


@app.post("/predict", response_model=PredictionOutput)
def predict(flight: FlightInput, request: Request) -> PredictionOutput:
    """Predict P(arrival delay >= 15 min) and top 3 themed drivers."""
    if flight.flight_date > date.today() + timedelta(days=365):
        raise _error_422(
            "INVALID_DATE",
            "flight_date must be within 365 days from today.",
        )
    predictor: Predictor = request.app.state.predictor
    try:
        return predictor.predict(flight)
    except UnknownAirlineError as exc:
        raise _error_422("UNKNOWN_AIRLINE", str(exc)) from exc
    except UnknownAirportError as exc:
        raise _error_422("UNKNOWN_AIRPORT", str(exc)) from exc
    except UnknownRouteError as exc:
        raise _error_422("UNKNOWN_ROUTE", str(exc)) from exc
    except InvalidFlightDateError as exc:
        raise _error_422("INVALID_DATE", str(exc)) from exc
    except InvalidDepartureTimeError as exc:
        raise _error_422("INVALID_TIME", str(exc)) from exc


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
