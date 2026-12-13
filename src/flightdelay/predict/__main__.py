"""CLI entrypoint for ``python -m flightdelay.predict``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from flightdelay.predict.predictor import DEFAULT_ARTIFACTS_DIR, Predictor
from flightdelay.schemas import FlightInput, PredictionOutput


def build_parser() -> argparse.ArgumentParser:
    """Create argument parser for single-flight prediction CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m flightdelay.predict",
        description="Predict P(arrival delay >= 15 min) from pre-departure flight info.",
    )
    parser.add_argument("--airline", required=True, help="IATA carrier code (e.g. AA).")
    parser.add_argument("--origin", required=True, help="Origin IATA airport code (e.g. JFK).")
    parser.add_argument("--dest", required=True, help="Destination IATA airport code (e.g. LAX).")
    parser.add_argument("--date", required=True, dest="flight_date", help="Date YYYY-MM-DD.")
    parser.add_argument("--time", required=True, dest="dep_time", help="Scheduled time HH:MM.")
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Path to runtime artifacts directory.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run single-flight prediction and print JSON output."""
    args: argparse.Namespace = build_parser().parse_args(argv)
    predictor: Predictor = Predictor.load(args.artifacts)
    flight = FlightInput(
        airline=args.airline,
        origin=args.origin,
        dest=args.dest,
        flight_date=date.fromisoformat(args.flight_date),
        scheduled_dep_time=args.dep_time,
    )
    output: PredictionOutput = predictor.predict(flight)
    print(output.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
