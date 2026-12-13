"""Online prediction subpackage."""

from flightdelay.predict.predictor import (
    InvalidDepartureTimeError,
    InvalidFlightDateError,
    Predictor,
    UnknownAirlineError,
    UnknownAirportError,
    UnknownRouteError,
)

__all__: list[str] = [
    "InvalidDepartureTimeError",
    "InvalidFlightDateError",
    "Predictor",
    "UnknownAirlineError",
    "UnknownAirportError",
    "UnknownRouteError",
]
