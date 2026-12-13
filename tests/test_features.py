"""Unit and parity tests for flightdelay.features (synthetic data, no network)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from flightdelay.constants import BANNED_FEATURE_COLUMNS
from flightdelay.features import (
    FEATURE_COLUMNS,
    SAMPLE_SPLIT_CONFIG,
    SplitConfig,
    build_features,
    build_train_features,
    fit_lookups,
    load_lookups,
    save_lookups,
    split_by_date,
)
from flightdelay.schemas import FlightInput


def _make_cleaned_df(rows: list[dict[str, object]]) -> pl.DataFrame:
    """Construct a cleaned-schema Polars DataFrame from synthetic row dicts."""
    return pl.DataFrame(
        rows,
        schema={
            "FlightDate": pl.Date,
            "Year": pl.Int16,
            "Month": pl.Int8,
            "DayofMonth": pl.Int8,
            "DayOfWeek": pl.Int8,
            "Reporting_Airline": pl.String,
            "Origin": pl.String,
            "Dest": pl.String,
            "CRSDepTime": pl.Int16,
            "CRSArrTime": pl.Int16,
            "crs_dep_hour": pl.Int8,
            "crs_arr_hour": pl.Int8,
            "CRSElapsedTime": pl.Float32,
            "Distance": pl.Float32,
            "is_late": pl.Int8,
        },
    )


def _sample_rows() -> list[dict[str, object]]:
    """Return a small 3-month synthetic dataset."""
    return [
        {
            "FlightDate": date(2023, 1, 10),
            "Year": 2023,
            "Month": 1,
            "DayofMonth": 10,
            "DayOfWeek": 2,
            "Reporting_Airline": "DL",
            "Origin": "ATL",
            "Dest": "LAX",
            "CRSDepTime": 1400,
            "CRSArrTime": 1630,
            "crs_dep_hour": 14,
            "crs_arr_hour": 16,
            "CRSElapsedTime": 270.0,
            "Distance": 1947.0,
            "is_late": 0,
        },
        {
            "FlightDate": date(2023, 2, 14),
            "Year": 2023,
            "Month": 2,
            "DayofMonth": 14,
            "DayOfWeek": 2,
            "Reporting_Airline": "AA",
            "Origin": "ORD",
            "Dest": "DFW",
            "CRSDepTime": 900,
            "CRSArrTime": 1130,
            "crs_dep_hour": 9,
            "crs_arr_hour": 11,
            "CRSElapsedTime": 150.0,
            "Distance": 802.0,
            "is_late": 1,
        },
        {
            "FlightDate": date(2023, 3, 20),
            "Year": 2023,
            "Month": 3,
            "DayofMonth": 20,
            "DayOfWeek": 1,
            "Reporting_Airline": "DL",
            "Origin": "ATL",
            "Dest": "LAX",
            "CRSDepTime": 1400,
            "CRSArrTime": 1630,
            "crs_dep_hour": 14,
            "crs_arr_hour": 16,
            "CRSElapsedTime": 270.0,
            "Distance": 1947.0,
            "is_late": 0,
        },
    ]


def test_feature_columns_no_banned_and_schema_parity() -> None:
    """Verify FEATURE_COLUMNS has no banned columns and train/serve schemas match."""
    assert not (set(FEATURE_COLUMNS) & BANNED_FEATURE_COLUMNS)

    df: pl.DataFrame = _make_cleaned_df(_sample_rows())
    x_train, y_train, lookups = build_train_features(df)
    x_eval, y_eval = build_features(df, lookups)

    assert tuple(x_train.columns) == FEATURE_COLUMNS
    assert tuple(x_eval.columns) == FEATURE_COLUMNS
    assert x_train.schema == x_eval.schema
    assert y_train.dtype == pl.Int8
    assert y_eval is not None and y_eval.dtype == pl.Int8


def test_leave_one_month_out_prevents_own_label_leakage() -> None:
    """Verify a month whose labels are all 1 does not receive rate 1.0 from itself."""
    rows: list[dict[str, object]] = [
        # Month 1: all 0
        {
            "FlightDate": date(2023, 1, 5),
            "Year": 2023,
            "Month": 1,
            "DayofMonth": 5,
            "DayOfWeek": 4,
            "Reporting_Airline": "DL",
            "Origin": "ATL",
            "Dest": "LAX",
            "CRSDepTime": 1000,
            "CRSArrTime": 1200,
            "crs_dep_hour": 10,
            "crs_arr_hour": 12,
            "CRSElapsedTime": 240.0,
            "Distance": 1947.0,
            "is_late": 0,
        },
        # Month 2: all 1 (for the same airline/route)
        {
            "FlightDate": date(2023, 2, 5),
            "Year": 2023,
            "Month": 2,
            "DayofMonth": 5,
            "DayOfWeek": 7,
            "Reporting_Airline": "DL",
            "Origin": "ATL",
            "Dest": "LAX",
            "CRSDepTime": 1000,
            "CRSArrTime": 1200,
            "crs_dep_hour": 10,
            "crs_arr_hour": 12,
            "CRSElapsedTime": 240.0,
            "Distance": 1947.0,
            "is_late": 1,
        },
    ]
    df: pl.DataFrame = _make_cleaned_df(rows)
    x_train, _, _ = build_train_features(df)

    # Row 1 belongs to Month 2 (label=1); its LOMO lookups come strictly from Month 1 (all 0)
    month2_row = x_train.row(1, named=True)
    assert month2_row["airline_late_rate"] == pytest.approx(0.0)
    assert month2_row["origin_late_rate"] == pytest.approx(0.0)
    assert month2_row["route_late_rate"] == pytest.approx(0.0)


def test_unknown_category_fallback_and_bayesian_smoothing() -> None:
    """Verify unseen categories fall back to global rate and 1-flight routes are smoothed."""
    rows: list[dict[str, object]] = []
    # 10 on-time flights on DL ATL-LAX, plus 1 late flight on rare route JFK-SFO
    for day in range(1, 11):
        rows.append(
            {
                "FlightDate": date(2023, 1, day),
                "Year": 2023,
                "Month": 1,
                "DayofMonth": day,
                "DayOfWeek": 1,
                "Reporting_Airline": "DL",
                "Origin": "ATL",
                "Dest": "LAX",
                "CRSDepTime": 1000,
                "CRSArrTime": 1200,
                "crs_dep_hour": 10,
                "crs_arr_hour": 12,
                "CRSElapsedTime": 240.0,
                "Distance": 1947.0,
                "is_late": 0,
            }
        )
    rows.append(
        {
            "FlightDate": date(2023, 1, 15),
            "Year": 2023,
            "Month": 1,
            "DayofMonth": 15,
            "DayOfWeek": 7,
            "Reporting_Airline": "UA",
            "Origin": "JFK",
            "Dest": "SFO",
            "CRSDepTime": 800,
            "CRSArrTime": 1130,
            "crs_dep_hour": 8,
            "crs_arr_hour": 11,
            "CRSElapsedTime": 330.0,
            "Distance": 2586.0,
            "is_late": 1,
        }
    )

    train_df: pl.DataFrame = _make_cleaned_df(rows)
    lookups = fit_lookups(train_df, smoothing=50.0)
    global_rate: float = float(lookups["global_late_rate"])
    assert global_rate == pytest.approx(1.0 / 11.0)

    # Smoothing pulls 1-flight late route (raw 1.0) strongly toward global_rate
    rare_route_rate: float = float(lookups["route_late_rate"]["JFK-SFO"])
    expected_smoothed: float = (1.0 + 50.0 * global_rate) / (1.0 + 50.0)
    assert rare_route_rate == pytest.approx(expected_smoothed)
    assert rare_route_rate < 0.15

    # Unseen airline/origin/dest/route fall back to global_late_rate
    unseen_df: pl.DataFrame = _make_cleaned_df(
        [
            {
                "FlightDate": date(2023, 3, 1),
                "Year": 2023,
                "Month": 3,
                "DayofMonth": 1,
                "DayOfWeek": 3,
                "Reporting_Airline": "ZZ",
                "Origin": "XXX",
                "Dest": "YYY",
                "CRSDepTime": 1200,
                "CRSArrTime": 1400,
                "crs_dep_hour": 12,
                "crs_arr_hour": 14,
                "CRSElapsedTime": 120.0,
                "Distance": 500.0,
                "is_late": 0,
            }
        ]
    )
    x_unseen, _ = build_features(unseen_df, lookups)
    unseen_row = x_unseen.row(0, named=True)
    assert unseen_row["airline_late_rate"] == pytest.approx(global_rate)
    assert unseen_row["origin_late_rate"] == pytest.approx(global_rate)
    assert unseen_row["dest_late_rate"] == pytest.approx(global_rate)
    assert unseen_row["route_late_rate"] == pytest.approx(global_rate)
    assert unseen_row["origin_hour_late_rate"] == pytest.approx(global_rate)


def test_split_by_date_ordering_overlap_and_conservation() -> None:
    """Verify chronological splits preserve all rows with zero overlap."""
    df: pl.DataFrame = _make_cleaned_df(_sample_rows())
    splits = split_by_date(df, SAMPLE_SPLIT_CONFIG)

    assert splits.val is None
    assert splits.train.height == 2
    assert splits.test.height == 1
    assert splits.train.height + splits.test.height == df.height
    assert splits.train["FlightDate"].max() < splits.test["FlightDate"].min()  # type: ignore[operator]

    bad_cfg = SplitConfig(
        train_start=date(2023, 1, 1),
        train_end=date(2023, 3, 15),
        val_start=date(2023, 3, 1),
        val_end=date(2023, 3, 31),
        test_start=date(2023, 4, 1),
        test_end=date(2023, 4, 30),
    )
    with pytest.raises(ValueError, match="strictly before"):
        split_by_date(df, bad_cfg)


def test_serving_parity_and_lookups_json_roundtrip(tmp_path: Path) -> None:
    """Verify single-row FlightInput serving parity and JSON lookups roundtrip."""
    train_df: pl.DataFrame = _make_cleaned_df(_sample_rows()[:2])
    x_train, _, lookups = build_train_features(train_df)

    lookups_path: Path = tmp_path / "lookups.json"
    save_lookups(lookups, lookups_path)
    loaded = load_lookups(lookups_path)

    flight = FlightInput(
        airline="DL",
        origin="ATL",
        dest="LAX",
        flight_date=date(2023, 3, 20),
        scheduled_dep_time="14:35",
    )
    dep_hour: int = int(flight.scheduled_dep_time.split(":")[0])
    serving_df: pl.DataFrame = pl.DataFrame(
        {
            "FlightDate": [flight.flight_date],
            "Reporting_Airline": [flight.airline],
            "Origin": [flight.origin],
            "Dest": [flight.dest],
            "crs_dep_hour": [dep_hour],
            "crs_arr_hour": [16],
            "CRSElapsedTime": [270.0],
            "Distance": [1947.0],
        }
    )

    x_serve, y_serve = build_features(serving_df, loaded)
    assert y_serve is None
    assert tuple(x_serve.columns) == tuple(x_train.columns)
    assert x_serve.schema == x_train.schema
    assert x_serve.height == 1
