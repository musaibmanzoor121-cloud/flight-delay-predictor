"""Training-only lookup tables (smoothed rates, volumes, metadata, US holidays)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

from flightdelay.constants import TARGET_COLUMN

SMOOTHING_STRENGTH: float = 50.0
HOLIDAY_YEARS: tuple[int, ...] = (2023, 2024, 2025, 2026)


def _generate_us_holidays(years: tuple[int, ...] = HOLIDAY_YEARS) -> list[str]:
    """Generate sorted ISO date strings for US federal holidays.

    Imports ``holidays`` lazily so runtime serving has no dependency on it.
    """
    import holidays  # dev-only dependency; not required at runtime

    us_holidays = holidays.country_holidays("US", years=list(years))
    return sorted(day.isoformat() for day in us_holidays)


def _smoothed_rate_map(
    df: pl.DataFrame,
    key_expr: pl.Expr,
    global_rate: float,
    smoothing: float,
) -> dict[str, float]:
    """Compute Bayesian-smoothed target rates keyed by ``key_expr``."""
    if df.height == 0:
        return {}
    agg: pl.DataFrame = df.select(
        key_expr.alias("_key"),
        pl.col(TARGET_COLUMN).cast(pl.Float64).alias("_y"),
    ).group_by("_key").agg(
        [
            pl.len().alias("_n"),
            pl.col("_y").sum().alias("_sum"),
        ]
    )
    result: dict[str, float] = {}
    for row in agg.iter_rows(named=True):
        key: str = str(row["_key"])
        n: float = float(row["_n"])
        s: float = float(row["_sum"])
        result[key] = (s + smoothing * global_rate) / (n + smoothing)
    return result


def _origin_dow_hour_volume_map(df: pl.DataFrame) -> tuple[dict[str, float], float]:
    """Compute typical daily scheduled departure volume per (Origin, DayOfWeek, crs_dep_hour)."""
    if df.height == 0:
        return {}, 0.0

    dow_days: pl.DataFrame = (
        df.select(["FlightDate", "DayOfWeek"])
        .unique()
        .group_by("DayOfWeek")
        .agg(pl.len().alias("_n_days"))
    )
    counts: pl.DataFrame = (
        df.group_by(["Origin", "DayOfWeek", "crs_dep_hour"])
        .agg(pl.len().alias("_n_flights"))
        .join(dow_days, on="DayOfWeek", how="left")
        .with_columns((pl.col("_n_flights") / pl.col("_n_days")).alias("_vol"))
    )

    volume_map: dict[str, float] = {}
    total_vol: float = 0.0
    for row in counts.iter_rows(named=True):
        key: str = f"{row['Origin']}|{int(row['DayOfWeek'])}|{int(row['crs_dep_hour'])}"
        vol: float = float(row["_vol"])
        volume_map[key] = vol
        total_vol += vol

    global_vol: float = total_vol / len(volume_map) if volume_map else 0.0
    return volume_map, global_vol


def _route_stats_map(df: pl.DataFrame) -> dict[str, dict[str, float]]:
    """Compute median Distance and median CRSElapsedTime per (Origin, Dest) route."""
    if df.height == 0:
        return {}
    agg: pl.DataFrame = (
        df.select(
            pl.concat_str([pl.col("Origin"), pl.col("Dest")], separator="-").alias("_route"),
            pl.col("Distance").cast(pl.Float64),
            pl.col("CRSElapsedTime").cast(pl.Float64),
        )
        .group_by("_route")
        .agg(
            [
                pl.col("Distance").median().alias("_dist"),
                pl.col("CRSElapsedTime").median().alias("_elapsed"),
            ]
        )
    )
    stats: dict[str, dict[str, float]] = {}
    for row in agg.iter_rows(named=True):
        stats[str(row["_route"])] = {
            "distance": round(float(row["_dist"]), 2),
            "crs_elapsed_time": round(float(row["_elapsed"]), 2),
        }
    return stats


def fit_lookups(
    train_df: pl.DataFrame,
    smoothing: float = SMOOTHING_STRENGTH,
    holiday_dates: list[str] | None = None,
    include_route_stats: bool = True,
) -> dict[str, Any]:
    """Fit smoothed late-rate and volume lookup tables strictly from training rows.

    Args:
        train_df: Training split DataFrame containing cleaned BTS columns and ``is_late``.
        smoothing: Bayesian prior strength pulling low-count groups toward ``global_late_rate``.
        holiday_dates: Optional pre-generated ISO holiday dates (avoids regenerating in LOMO).
        include_route_stats: Whether to compute median route distance and elapsed time.

    Returns:
        JSON-serializable lookup dictionary for ``build_features()`` and ``/meta``.
    """
    global_late_rate: float = (
        float(train_df[TARGET_COLUMN].cast(pl.Float64).mean()) if train_df.height > 0 else 0.0
    )

    airline_rates: dict[str, float] = _smoothed_rate_map(
        train_df, pl.col("Reporting_Airline"), global_late_rate, smoothing
    )
    origin_rates: dict[str, float] = _smoothed_rate_map(
        train_df, pl.col("Origin"), global_late_rate, smoothing
    )
    dest_rates: dict[str, float] = _smoothed_rate_map(
        train_df, pl.col("Dest"), global_late_rate, smoothing
    )
    route_rates: dict[str, float] = _smoothed_rate_map(
        train_df,
        pl.concat_str([pl.col("Origin"), pl.col("Dest")], separator="-"),
        global_late_rate,
        smoothing,
    )
    origin_hour_rates: dict[str, float] = _smoothed_rate_map(
        train_df,
        pl.concat_str(
            [pl.col("Origin"), pl.col("crs_dep_hour").cast(pl.String)],
            separator="|",
        ),
        global_late_rate,
        smoothing,
    )

    origin_hour_volume, global_origin_hour_volume = _origin_dow_hour_volume_map(train_df)
    route_stats: dict[str, dict[str, float]] = (
        _route_stats_map(train_df) if include_route_stats else {}
    )

    airlines: list[str] = (
        sorted(train_df["Reporting_Airline"].unique().to_list()) if train_df.height > 0 else []
    )
    airports_set: set[str] = set()
    if train_df.height > 0:
        airports_set.update(train_df["Origin"].unique().to_list())
        airports_set.update(train_df["Dest"].unique().to_list())

    return {
        "smoothing_strength": float(smoothing),
        "global_late_rate": global_late_rate,
        "global_origin_hour_volume": global_origin_hour_volume,
        "airline_late_rate": airline_rates,
        "origin_late_rate": origin_rates,
        "dest_late_rate": dest_rates,
        "route_late_rate": route_rates,
        "origin_hour_late_rate": origin_hour_rates,
        "origin_hour_volume": origin_hour_volume,
        "route_stats": route_stats,
        "airlines": airlines,
        "airports": sorted(airports_set),
        "holidays": holiday_dates if holiday_dates is not None else _generate_us_holidays(),
    }


def save_lookups(lookups: dict[str, Any], path: Path) -> Path:
    """Persist lookup tables as compact JSON (intended for ``artifacts/lookups.json``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(lookups, fh, separators=(",", ":"), sort_keys=True)
    return path


def load_lookups(path: Path) -> dict[str, Any]:
    """Load pre-computed lookup tables from JSON at runtime (no ``holidays`` needed)."""
    if not path.exists():
        raise FileNotFoundError(f"Lookups file not found: {path}")
    return dict(json.loads(path.read_text(encoding="utf-8")))
