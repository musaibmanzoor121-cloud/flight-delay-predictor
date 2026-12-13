"""Online inference Predictor backed by runtime artifacts only."""

from __future__ import annotations

import calendar
import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import pandas as pd
import polars as pl

from flightdelay.features.build import FEATURE_COLUMNS, build_features
from flightdelay.features.lookups import load_lookups
from flightdelay.schemas import FlightInput, PredictionOutput, ReasonContribution

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
DEFAULT_ARTIFACTS_DIR: Path = REPO_ROOT / "artifacts"

ThemeName = Literal["time_of_day", "route_and_airports", "airline", "season_and_holidays"]

THEME_FEATURES: dict[ThemeName, tuple[str, ...]] = {
    "time_of_day": (
        "crs_dep_hour",
        "crs_arr_hour",
        "origin_hour_late_rate",
        "origin_hour_volume",
    ),
    "route_and_airports": (
        "origin",
        "dest",
        "origin_late_rate",
        "dest_late_rate",
        "route_late_rate",
        "distance",
        "crs_elapsed_time",
    ),
    "airline": ("airline", "airline_late_rate"),
    "season_and_holidays": (
        "month",
        "day_of_week",
        "day_of_month",
        "is_weekend",
        "days_to_nearest_holiday",
    ),
}


class UnknownAirlineError(ValueError):
    """Raised when the requested airline code is not in the training vocabulary."""


class UnknownAirportError(ValueError):
    """Raised when the origin or destination airport code is not in the vocabulary."""


class UnknownRouteError(ValueError):
    """Raised when the origin-dest route has no entry in route_stats."""


class InvalidFlightDateError(ValueError):
    """Raised when flight_date is in the past."""


class InvalidDepartureTimeError(ValueError):
    """Raised when scheduled_dep_time is not a valid 24-hour HH:MM string."""


def _parse_dep_hour(scheduled_dep_time: str) -> int:
    """Validate HH:MM 24-hour string and return departure hour (0..23)."""
    match = re.fullmatch(r"(\d{2}):(\d{2})", scheduled_dep_time.strip())
    if not match:
        raise InvalidDepartureTimeError(
            f"scheduled_dep_time must be in HH:MM 24-hour format, got {scheduled_dep_time!r}"
        )
    hour, minute = int(match.group(1)), int(match.group(2))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise InvalidDepartureTimeError(
            f"Invalid scheduled_dep_time {scheduled_dep_time!r}: hour must be 00..23, "
            "minute 00..59."
        )
    return hour


def _time_of_day_label(hour: int) -> str:
    """Return human-readable time-of-day label for departure hour."""
    if hour < 6:
        return "Late-night"
    if hour < 12:
        return "Morning"
    if hour < 18:
        return "Afternoon"
    return "Evening"


def _format_theme_text(
    theme: ThemeName,
    direction: Literal["raises", "lowers"],
    context: dict[str, Any],
) -> str:
    """Build a user-friendly sentence with one concrete detail for each theme."""
    dep_tod: str = _time_of_day_label(int(context["dep_hour"]))
    origin: str = str(context["origin"])
    dest: str = str(context["dest"])
    airline: str = str(context["airline"])
    month_name: str = calendar.month_name[int(context["month"])]
    day_kind: str = "a weekend" if bool(context["is_weekend"]) else "a weekday"
    near_holiday: bool = int(context["days_to_nearest_holiday"]) <= 3

    if theme == "time_of_day":
        if direction == "raises":
            return f"{dep_tod} departures from {origin} tend to run late"
        return f"{dep_tod} departures from {origin} tend to run on time"

    if theme == "route_and_airports":
        if direction == "raises":
            return f"Flights on the {origin} to {dest} route experience more delays"
        return f"Flights on the {origin} to {dest} route are typically on time"

    if theme == "airline":
        if direction == "raises":
            return f"Carrier {airline} has a higher historical delay rate"
        return f"Carrier {airline} is usually on time"

    # season_and_holidays (never mention day_of_month)
    if near_holiday:
        if direction == "raises":
            return f"Traveling near a US holiday in {month_name} raises risk"
        return f"Holiday-period scheduling in {month_name} lowers risk"
    if direction == "raises":
        return f"Flying on {day_kind} in {month_name} raises risk"
    return f"Flying on {day_kind} in {month_name} favors on-time arrival"


def _to_lgb_matrix(
    x_df: pl.DataFrame,
    lookups: dict[str, Any],
    feature_columns: tuple[str, ...],
) -> pd.DataFrame:
    """Convert single-row Polars features to LightGBM pandas DataFrame."""
    pdf: pd.DataFrame = x_df.select(list(feature_columns)).to_pandas()
    airlines: list[str] = list(lookups.get("airlines", []))
    airports: list[str] = list(lookups.get("airports", []))
    if "airline" in feature_columns:
        pdf["airline"] = pd.Categorical(pdf["airline"], categories=airlines)
    if "origin" in feature_columns:
        pdf["origin"] = pd.Categorical(pdf["origin"], categories=airports)
    if "dest" in feature_columns:
        pdf["dest"] = pd.Categorical(pdf["dest"], categories=airports)
    return pdf


class Predictor:
    """Stateless runtime predictor backed by ``artifacts/`` only."""

    def __init__(
        self,
        booster: lgb.Booster,
        calibrator: dict[str, Any],
        lookups: dict[str, Any],
        feature_columns: tuple[str, ...],
    ) -> None:
        self.booster: lgb.Booster = booster
        self.calibrator: dict[str, Any] = calibrator
        self.lookups: dict[str, Any] = lookups
        self.feature_columns: tuple[str, ...] = feature_columns
        self._airlines_set: set[str] = set(lookups.get("airlines", []))
        self._airports_set: set[str] = set(lookups.get("airports", []))
        self._route_stats: dict[str, dict[str, float]] = dict(lookups.get("route_stats", {}))
        self._x_thresholds: npt.NDArray[np.float64] = np.asarray(
            calibrator["x_thresholds"], dtype=np.float64
        )
        self._y_values: npt.NDArray[np.float64] = np.asarray(
            calibrator["y_values"], dtype=np.float64
        )

    @classmethod
    def load(cls, artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> Predictor:
        """Load ``model.lgb``, ``calibrator.json``, ``lookups.json``, and feature list."""
        model_path: Path = artifacts_dir / "model.lgb"
        cal_path: Path = artifacts_dir / "calibrator.json"
        lookups_path: Path = artifacts_dir / "lookups.json"
        train_cfg_path: Path = artifacts_dir / "train_config.json"
        chosen_cfg_path: Path = artifacts_dir / "chosen_config.json"

        for required in (model_path, cal_path, lookups_path, train_cfg_path):
            if not required.exists():
                raise FileNotFoundError(f"Required runtime artifact missing: {required}")

        booster: lgb.Booster = lgb.Booster(model_file=str(model_path))
        calibrator: dict[str, Any] = json.loads(cal_path.read_text(encoding="utf-8"))
        lookups: dict[str, Any] = load_lookups(lookups_path)
        train_cfg: dict[str, Any] = json.loads(train_cfg_path.read_text(encoding="utf-8"))

        feature_columns: tuple[str, ...] = tuple(
            train_cfg.get("feature_columns", FEATURE_COLUMNS)
        )
        if chosen_cfg_path.exists():
            chosen_cfg: dict[str, Any] = json.loads(chosen_cfg_path.read_text(encoding="utf-8"))
            if chosen_cfg.get("config_name") == train_cfg.get("config_name"):
                feature_columns = tuple(chosen_cfg.get("feature_columns", feature_columns))

        return cls(
            booster=booster,
            calibrator=calibrator,
            lookups=lookups,
            feature_columns=feature_columns,
        )

    def build_serving_row(self, flight: FlightInput) -> tuple[pl.DataFrame, dict[str, Any]]:
        """Validate ``FlightInput`` and build the raw single-row DataFrame + context."""
        airline: str = flight.airline.strip().upper()
        origin: str = flight.origin.strip().upper()
        dest: str = flight.dest.strip().upper()

        if airline not in self._airlines_set:
            raise UnknownAirlineError(f"Unknown airline code: {airline!r}")
        if origin not in self._airports_set:
            raise UnknownAirportError(f"Unknown origin airport code: {origin!r}")
        if dest not in self._airports_set:
            raise UnknownAirportError(f"Unknown destination airport code: {dest!r}")

        route_key: str = f"{origin}-{dest}"
        if route_key not in self._route_stats:
            raise UnknownRouteError(
                f"Unknown route {route_key!r}: no historical route_stats available."
            )

        if flight.flight_date < date.today():
            raise InvalidFlightDateError(
                f"flight_date must not be in the past, got {flight.flight_date.isoformat()}"
            )

        dep_hour: int = _parse_dep_hour(flight.scheduled_dep_time)
        stats: dict[str, float] = self._route_stats[route_key]
        elapsed: float = float(stats["crs_elapsed_time"])
        distance: float = float(stats["distance"])
        arr_hour: int = (dep_hour + round(elapsed / 60.0)) % 24

        row_df: pl.DataFrame = pl.DataFrame(
            {
                "FlightDate": [flight.flight_date],
                "Reporting_Airline": [airline],
                "Origin": [origin],
                "Dest": [dest],
                "crs_dep_hour": [dep_hour],
                "crs_arr_hour": [arr_hour],
                "CRSElapsedTime": [elapsed],
                "Distance": [distance],
            }
        )
        context: dict[str, Any] = {
            "airline": airline,
            "origin": origin,
            "dest": dest,
            "dep_hour": dep_hour,
            "arr_hour": arr_hour,
            "month": flight.flight_date.month,
            "is_weekend": flight.flight_date.isoweekday() in (6, 7),
        }
        return row_df, context

    def predict(self, flight: FlightInput) -> PredictionOutput:
        """Predict P(arrival delay >= 15 min) and top 3 themed human-readable reasons."""
        row_df, context = self.build_serving_row(flight)
        x_pl, _ = build_features(row_df, self.lookups, feature_columns=self.feature_columns)
        if "days_to_nearest_holiday" in x_pl.columns:
            context["days_to_nearest_holiday"] = int(x_pl["days_to_nearest_holiday"][0])
        else:
            context["days_to_nearest_holiday"] = 7

        x_pd: pd.DataFrame = _to_lgb_matrix(x_pl, self.lookups, self.feature_columns)

        raw_p: float = float(self.booster.predict(x_pd)[0])
        cal_p: float = float(
            np.clip(
                np.interp(np.clip(raw_p, 0.0, 1.0), self._x_thresholds, self._y_values),
                0.0,
                1.0,
            )
        )

        base_rate: float = float(self.lookups["global_late_rate"])
        if cal_p < 0.8 * base_rate:
            risk_level: Literal["low", "moderate", "high"] = "low"
        elif cal_p >= 1.3 * base_rate:
            risk_level = "high"
        else:
            risk_level = "moderate"

        contribs: npt.NDArray[np.float64] = np.asarray(
            self.booster.predict(x_pd, pred_contrib=True), dtype=np.float64
        )[0][:-1]
        feat_contrib: dict[str, float] = dict(
            zip(self.feature_columns, contribs.tolist(), strict=True)
        )

        theme_totals: list[tuple[ThemeName, float]] = []
        for theme_name, feat_group in THEME_FEATURES.items():
            present = [f for f in feat_group if f in feat_contrib]
            if not present:
                continue
            theme_sum: float = sum(feat_contrib[f] for f in present)
            theme_totals.append((theme_name, theme_sum))

        theme_totals.sort(key=lambda item: abs(item[1]), reverse=True)
        top3: list[tuple[ThemeName, float]] = theme_totals[:3]

        max_abs: float = max((abs(eff) for _, eff in top3), default=0.0)
        reasons: list[ReasonContribution] = []
        for theme_name, eff in top3:
            direction: Literal["raises", "lowers"] = "raises" if eff >= 0.0 else "lowers"
            ratio: float = (abs(eff) / max_abs) if max_abs > 0.0 else 0.0
            if ratio >= 0.66 and max_abs > 0.0:
                strength: Literal["small", "moderate", "large"] = "large"
            elif ratio >= 0.33 and max_abs > 0.0:
                strength = "moderate"
            else:
                strength = "small"

            reasons.append(
                ReasonContribution(
                    theme=theme_name,
                    text=_format_theme_text(theme_name, direction, context),
                    direction=direction,
                    strength=strength,
                )
            )

        return PredictionOutput(
            delay_probability=round(cal_p, 6),
            risk_level=risk_level,
            top_reasons=reasons,
        )
