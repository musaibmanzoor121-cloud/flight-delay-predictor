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
    FlightInput,
    HealthResponse,
    MetaResponse,
    PredictionOutput,
)
from flightdelay.meta import build_meta, destinations_for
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

    app.state.predictor = predictor
    app.state.artifacts_dir = artifacts_dir
    app.state.train_cfg = train_cfg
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
    artifacts_dir: Path = request.app.state.artifacts_dir
    return build_meta(predictor, artifacts_dir)


@app.get("/destinations/{origin}", response_model=list[str])
def destinations(origin: str, request: Request) -> list[str]:
    """Return valid destination airport codes for a given origin airport."""
    predictor: Predictor = request.app.state.predictor
    try:
        return destinations_for(predictor, origin)
    except UnknownAirportError as exc:
        raise _error_422("UNKNOWN_AIRPORT", str(exc)) from exc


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
