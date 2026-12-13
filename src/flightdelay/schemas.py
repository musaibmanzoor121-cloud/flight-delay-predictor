"""Pydantic request and response schemas for the Flight Delay Predictor."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field


class FlightInput(BaseModel):
    """Pre-departure flight details submitted for delay probability prediction."""

    airline: str = Field(
        ...,
        min_length=2,
        max_length=3,
        pattern=r"^[A-Z0-9]{2,3}$",
        description="IATA carrier code (uppercase, e.g. AA, DL, B6).",
    )
    origin: str = Field(
        ...,
        min_length=3,
        max_length=3,
        pattern=r"^[A-Z]{3}$",
        description="Origin IATA airport code (3 uppercase letters, e.g. JFK).",
    )
    dest: str = Field(
        ...,
        min_length=3,
        max_length=3,
        pattern=r"^[A-Z]{3}$",
        description="Destination IATA airport code (3 uppercase letters, e.g. LAX).",
    )
    flight_date: date = Field(..., description="Scheduled departure date (YYYY-MM-DD).")
    scheduled_dep_time: str = Field(
        ...,
        pattern=r"^\d{2}:\d{2}$",
        description="Scheduled local departure time in 24-hour HH:MM format.",
    )


class ReasonContribution(BaseModel):
    """Themed explanation of a top factor driving the predicted delay probability."""

    theme: Literal["time_of_day", "route_and_airports", "airline", "season_and_holidays"] = Field(
        ...,
        description="Human-friendly feature theme.",
    )
    text: str = Field(..., description="User-friendly explanation sentence.")
    direction: Literal["raises", "lowers"] = Field(
        ...,
        description="Whether this theme raises or lowers delay risk.",
    )
    strength: Literal["small", "moderate", "large"] = Field(
        ...,
        description="Relative magnitude compared to the largest theme contribution.",
    )


class PredictionOutput(BaseModel):
    """Model prediction response with calibrated probability and top 3 themed drivers."""

    delay_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Calibrated P(arrival delay >= 15 min).",
    )
    risk_level: Literal["low", "moderate", "high"] = Field(
        ...,
        description="Categorical delay risk tier relative to global base rate.",
    )
    top_reasons: list[ReasonContribution] = Field(
        ...,
        description="Top 3 themed drivers ordered by absolute contribution.",
    )


class AirlineInfo(BaseModel):
    """Carrier code and human-readable airline name."""

    code: str = Field(..., description="IATA carrier code.")
    name: str = Field(..., description="Carrier display name.")


class TestMetricsSummary(BaseModel):
    """Summary of offline test-set discrimination and calibration metrics."""

    roc_auc: float = Field(..., description="Test-set ROC-AUC.")
    ece: float = Field(..., description="Test-set Expected Calibration Error.")
    top_decile_lift: float | None = Field(
        default=None,
        description="Test-set top-decile lift over base rate.",
    )


class HealthResponse(BaseModel):
    """Service health check response."""

    status: Literal["ok"] = Field(..., description="Service health status.")
    model_trained_at: str | None = Field(
        default=None,
        description="UTC timestamp when the loaded model was trained.",
    )
    n_training_rows: int | None = Field(
        default=None,
        description="Number of training rows used to fit the loaded model.",
    )


class MetaResponse(BaseModel):
    """Metadata about supported airlines, airports, base rate, and model metrics."""

    airlines: list[AirlineInfo] = Field(..., description="Supported airlines with names.")
    airports: list[str] = Field(..., description="Supported IATA airport codes.")
    base_late_rate: float = Field(..., description="Training global late-arrival rate.")
    test_metrics_summary: TestMetricsSummary | None = Field(
        default=None,
        description="Test-set ROC-AUC and ECE from metrics.json if available.",
    )
    data_period: str | None = Field(
        default=None,
        description="Training/evaluation data date range.",
    )
