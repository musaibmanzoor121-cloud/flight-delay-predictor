"""Extend the ``holidays`` list in ``artifacts/lookups.json`` to cover 2023-2032."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import holidays

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_LOOKUPS_PATH: Path = REPO_ROOT / "artifacts/lookups.json"
START_YEAR: int = 2023
END_YEAR: int = 2032


def extend_holidays_in_lookups(
    lookups_path: Path = DEFAULT_LOOKUPS_PATH,
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
) -> list[str]:
    """Rewrite only the ``holidays`` key in ``lookups_path`` for ``start_year..end_year``."""
    if not lookups_path.exists():
        raise FileNotFoundError(f"Lookups file not found: {lookups_path}")

    data: dict[str, Any] = json.loads(lookups_path.read_text(encoding="utf-8"))
    us_holidays = holidays.country_holidays("US", years=list(range(start_year, end_year + 1)))
    holiday_dates: list[str] = sorted(day.isoformat() for day in us_holidays)
    data["holidays"] = holiday_dates

    with lookups_path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, separators=(",", ":"), sort_keys=True)
    return holiday_dates


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint to extend US federal holidays in lookups.json."""
    parser = argparse.ArgumentParser(description="Extend holidays in artifacts/lookups.json.")
    parser.add_argument(
        "--path",
        type=Path,
        default=DEFAULT_LOOKUPS_PATH,
        help="Path to lookups.json.",
    )
    args: argparse.Namespace = parser.parse_args(argv)
    dates = extend_holidays_in_lookups(args.path)
    print(f"Updated {args.path} with {len(dates)} US federal holidays ({START_YEAR}-{END_YEAR}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
