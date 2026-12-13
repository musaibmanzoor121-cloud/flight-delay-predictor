"""Shared pre-departure feature engineering for training and online serving."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Any

import polars as pl

from flightdelay.constants import TARGET_COLUMN
from flightdelay.features.lookups import fit_lookups

FEATURE_COLUMNS: tuple[str, ...] = (
    "month",
    "day_of_week",
    "day_of_month",
    "is_weekend",
    "days_to_nearest_holiday",
    "crs_dep_hour",
    "crs_arr_hour",
    "crs_elapsed_time",
    "distance",
    "airline",
    "origin",
    "dest",
    "airline_late_rate",
    "origin_late_rate",
    "dest_late_rate",
    "route_late_rate",
    "origin_hour_late_rate",
    "origin_hour_volume",
)

FEATURE_DTYPES: dict[str, pl.DataType] = {
    "month": pl.Int8(),
    "day_of_week": pl.Int8(),
    "day_of_month": pl.Int8(),
    "is_weekend": pl.Int8(),
    "days_to_nearest_holiday": pl.Int8(),
    "crs_dep_hour": pl.Int8(),
    "crs_arr_hour": pl.Int8(),
    "crs_elapsed_time": pl.Float32(),
    "distance": pl.Float32(),
    "airline": pl.String(),
    "origin": pl.String(),
    "dest": pl.String(),
    "airline_late_rate": pl.Float32(),
    "origin_late_rate": pl.Float32(),
    "dest_late_rate": pl.Float32(),
    "route_late_rate": pl.Float32(),
    "origin_hour_late_rate": pl.Float32(),
    "origin_hour_volume": pl.Float32(),
}


def _map_float_lookup(
    key_expr: pl.Expr,
    mapping: dict[str, float],
    default: float,
    alias: str,
) -> pl.Expr:
    """Map string keys to Float32 values with a safe fallback for unseen keys."""
    if not mapping:
        return pl.lit(default, dtype=pl.Float32).alias(alias)
    return key_expr.replace_strict(
        mapping,
        default=default,
        return_dtype=pl.Float32,
    ).alias(alias)


def _days_to_nearest_holiday_expr(
    flight_dates: pl.Series,
    holiday_iso_dates: list[str],
) -> pl.Expr:
    """Compute min absolute days to nearest US holiday (capped at 7) via unique dates."""
    if flight_dates.len() == 0 or not holiday_iso_dates:
        return pl.lit(7, dtype=pl.Int8).alias("days_to_nearest_holiday")

    parsed_holidays: list[date] = [date.fromisoformat(d) for d in holiday_iso_dates]
    unique_dates: list[date] = flight_dates.unique().to_list()
    date_to_dist: dict[date, int] = {}
    for fd in unique_dates:
        if fd is None:
            continue
        min_dist: int = min(abs((fd - hd).days) for hd in parsed_holidays)
        date_to_dist[fd] = min(min_dist, 7)

    if not date_to_dist:
        return pl.lit(7, dtype=pl.Int8).alias("days_to_nearest_holiday")

    return (
        pl.col("FlightDate")
        .cast(pl.Date)
        .replace_strict(date_to_dist, default=7, return_dtype=pl.Int8)
        .alias("days_to_nearest_holiday")
    )


def build_features(
    df: pl.DataFrame,
    lookups: dict[str, Any] | None = None,
    feature_columns: Sequence[str] | None = None,
) -> tuple[pl.DataFrame, pl.Series | None]:
    """Build leakage-free pre-departure features for val, test, or online serving.

    This single function is shared across offline evaluation and online serving
    to eliminate train/serve skew. Unknown airlines, airports, or routes fall
    back to the training global late rate without raising errors.

    Args:
        df: Input DataFrame containing cleaned BTS columns or a single-row
            serving DataFrame.
        lookups: Pre-computed lookup dictionary from ``fit_lookups()`` or
            ``load_lookups()``.
        feature_columns: Optional subset/order of ``FEATURE_COLUMNS`` to output.

    Returns:
        Tuple ``(X, y)`` where ``X`` has exact ``feature_columns`` and dtypes,
        and ``y`` is the ``is_late`` ``pl.Series`` (``Int8``) if present, else ``None``.
    """
    if lookups is None:
        raise ValueError("lookups must be provided to build_features().")

    active_cols: tuple[str, ...] = (
        tuple(feature_columns) if feature_columns is not None else FEATURE_COLUMNS
    )
    global_rate: float = float(lookups["global_late_rate"])
    global_vol: float = float(lookups.get("global_origin_hour_volume", 0.0))
    holiday_dates: list[str] = list(lookups.get("holidays", []))

    airline_map: dict[str, float] = dict(lookups.get("airline_late_rate", {}))
    origin_map: dict[str, float] = dict(lookups.get("origin_late_rate", {}))
    dest_map: dict[str, float] = dict(lookups.get("dest_late_rate", {}))
    route_map: dict[str, float] = dict(lookups.get("route_late_rate", {}))
    origin_hour_map: dict[str, float] = dict(lookups.get("origin_hour_late_rate", {}))
    volume_map: dict[str, float] = dict(lookups.get("origin_hour_volume", {}))

    if df.height == 0:
        empty_schema = {c: FEATURE_DTYPES[c] for c in active_cols}
        empty_x = pl.DataFrame(schema=empty_schema)
        empty_y = (
            pl.Series(TARGET_COLUMN, [], dtype=pl.Int8) if TARGET_COLUMN in df.columns else None
        )
        return empty_x, empty_y

    flight_date_col: pl.Expr = pl.col("FlightDate").cast(pl.Date)
    month_expr: pl.Expr = (
        pl.col("Month").cast(pl.Int8)
        if "Month" in df.columns
        else flight_date_col.dt.month().cast(pl.Int8)
    )
    dow_expr: pl.Expr = (
        pl.col("DayOfWeek").cast(pl.Int8)
        if "DayOfWeek" in df.columns
        else flight_date_col.dt.weekday().cast(pl.Int8)
    )
    dom_expr: pl.Expr = (
        pl.col("DayofMonth").cast(pl.Int8)
        if "DayofMonth" in df.columns
        else flight_date_col.dt.day().cast(pl.Int8)
    )

    airline_expr: pl.Expr = pl.col("Reporting_Airline").cast(pl.String).str.strip_chars()
    origin_expr: pl.Expr = pl.col("Origin").cast(pl.String).str.strip_chars()
    dest_expr: pl.Expr = pl.col("Dest").cast(pl.String).str.strip_chars()
    dep_hour_expr: pl.Expr = pl.col("crs_dep_hour").cast(pl.Int8)

    route_key_expr: pl.Expr = pl.concat_str([origin_expr, dest_expr], separator="-")
    origin_hour_key_expr: pl.Expr = pl.concat_str(
        [origin_expr, dep_hour_expr.cast(pl.String)],
        separator="|",
    )
    volume_key_expr: pl.Expr = pl.concat_str(
        [origin_expr, dow_expr.cast(pl.String), dep_hour_expr.cast(pl.String)],
        separator="|",
    )

    x_df: pl.DataFrame = df.select(
        [
            month_expr.alias("month"),
            dow_expr.alias("day_of_week"),
            dom_expr.alias("day_of_month"),
            dow_expr.is_in([6, 7]).cast(pl.Int8).alias("is_weekend"),
            _days_to_nearest_holiday_expr(df["FlightDate"].cast(pl.Date), holiday_dates),
            dep_hour_expr.alias("crs_dep_hour"),
            pl.col("crs_arr_hour").cast(pl.Int8).alias("crs_arr_hour"),
            pl.col("CRSElapsedTime").cast(pl.Float32).alias("crs_elapsed_time"),
            pl.col("Distance").cast(pl.Float32).alias("distance"),
            airline_expr.alias("airline"),
            origin_expr.alias("origin"),
            dest_expr.alias("dest"),
            _map_float_lookup(airline_expr, airline_map, global_rate, "airline_late_rate"),
            _map_float_lookup(origin_expr, origin_map, global_rate, "origin_late_rate"),
            _map_float_lookup(dest_expr, dest_map, global_rate, "dest_late_rate"),
            _map_float_lookup(route_key_expr, route_map, global_rate, "route_late_rate"),
            _map_float_lookup(
                origin_hour_key_expr,
                origin_hour_map,
                global_rate,
                "origin_hour_late_rate",
            ),
            _map_float_lookup(volume_key_expr, volume_map, global_vol, "origin_hour_volume"),
        ]
    ).select(list(active_cols))

    y_series: pl.Series | None = (
        df[TARGET_COLUMN].cast(pl.Int8) if TARGET_COLUMN in df.columns else None
    )
    return x_df, y_series


def build_train_features(
    train_df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.Series, dict[str, Any]]:
    """Build training features using leave-one-month-out (LOMO) lookup encoding.

    For each ``(Year, Month)`` in ``train_df``, rate and volume lookups are
    fitted strictly on all *other* year-months so no training row's own label
    contributes to its rate features. Also returns ``lookups_full`` fitted on
    all training rows for val/test/serving.

    Args:
        train_df: Training split DataFrame containing cleaned BTS columns and ``is_late``.

    Returns:
        Tuple ``(X, y, lookups_full)`` with identical columns and dtypes to
        ``build_features()``.
    """
    if TARGET_COLUMN not in train_df.columns:
        raise ValueError(f"train_df must contain target column {TARGET_COLUMN!r}")

    lookups_full: dict[str, Any] = fit_lookups(train_df)
    holidays_list: list[str] = list(lookups_full["holidays"])

    if train_df.height == 0:
        empty_x, empty_y = build_features(train_df, lookups_full)
        assert empty_y is not None
        return empty_x, empty_y, lookups_full

    indexed: pl.DataFrame = train_df.with_columns(
        pl.arange(0, train_df.height, eager=True).alias("_row_idx")
    )
    year_col: pl.Expr = (
        pl.col("Year").cast(pl.Int16)
        if "Year" in indexed.columns
        else pl.col("FlightDate").cast(pl.Date).dt.year().cast(pl.Int16)
    )
    month_col: pl.Expr = (
        pl.col("Month").cast(pl.Int8)
        if "Month" in indexed.columns
        else pl.col("FlightDate").cast(pl.Date).dt.month().cast(pl.Int8)
    )
    indexed = indexed.with_columns((year_col.cast(pl.Int32) * 100 + month_col).alias("_ym"))

    distinct_yms: list[int] = sorted(indexed["_ym"].unique().to_list())
    x_parts: list[pl.DataFrame] = []

    for ym in distinct_yms:
        month_slice: pl.DataFrame = indexed.filter(pl.col("_ym") == ym)
        other_slice: pl.DataFrame = indexed.filter(pl.col("_ym") != ym)
        month_lookups: dict[str, Any] = fit_lookups(
            other_slice,
            holiday_dates=holidays_list,
            include_route_stats=False,
        )
        x_slice, _ = build_features(month_slice, month_lookups)
        x_parts.append(x_slice.with_columns(month_slice["_row_idx"]))

    x_combined: pl.DataFrame = (
        pl.concat(x_parts)
        .sort("_row_idx")
        .drop("_row_idx")
        .select(list(FEATURE_COLUMNS))
    )
    y_series: pl.Series = train_df[TARGET_COLUMN].cast(pl.Int8)
    return x_combined, y_series, lookups_full
