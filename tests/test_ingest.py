"""Unit and integration tests for flightdelay.ingest (no network calls)."""

from __future__ import annotations

import urllib.error
import zipfile
from datetime import date
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest

from flightdelay.constants import BANNED_FEATURE_COLUMNS, TARGET_COLUMN
from flightdelay.ingest.bts import clean, download, expected_csv_filename, run_ingest


def _write_synthetic_bts_csv(path: Path) -> None:
    """Write a synthetic BTS CSV covering filtering, target, hour 2400, and duplicates."""
    header: str = (
        "FlightDate,Year,Month,DayofMonth,DayOfWeek,Reporting_Airline,"
        "Origin,Dest,CRSDepTime,CRSArrTime,CRSElapsedTime,Distance,"
        "Cancelled,Diverted,ArrDelay,TaxiOut,DepDelay"
    )
    rows: list[str] = [
        # 1. On-time boundary (ArrDelay = 14 -> is_late = 0)
        "2023-01-05,2023,1,5,4,DL,ATL,LAX,1435,1650,255.0,1947.0,0.00,0.00,14.00,15.0,5.0",
        # 2. Exact duplicate of row 1 (must be deduped)
        "2023-01-05,2023,1,5,4,DL,ATL,LAX,1435,1650,255.0,1947.0,0.00,0.00,14.00,15.0,5.0",
        # 3. Late boundary (ArrDelay = 15 -> is_late = 1) + hour 2400 -> 0
        "2023-01-06,2023,1,6,5,AA,ORD,DFW,2400,2400,150.0,802.0,0.00,0.00,15.00,20.0,18.0",
        # 4. Cancelled row (must be dropped)
        "2023-01-07,2023,1,7,6,UA,DEN,SFO,900,1045,165.0,967.0,1.00,0.00,,0.0,0.0",
        # 5. Diverted row (must be dropped)
        "2023-01-08,2023,1,8,7,WN,LAS,PHX,1115,1220,65.0,255.0,0.00,1.00,,10.0,0.0",
        # 6. Null ArrDelay (must be dropped)
        "2023-01-09,2023,1,9,1,DL,JFK,BOS,800,915,75.0,187.0,0.00,0.00,,12.0,0.0",
    ]
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")


def test_clean_filters_targets_hours_dtypes_and_leakage(tmp_path: Path) -> None:
    """Verify clean() filtering, is_late target, 2400->0 hours, dtypes, and no leakage."""
    raw_csv: Path = tmp_path / expected_csv_filename(2023, 1)
    interim_dir: Path = tmp_path / "interim"
    _write_synthetic_bts_csv(raw_csv)

    out_path: Path = clean(raw_csv, interim_dir=interim_dir)
    assert out_path == interim_dir / "flights_2023_01.parquet"
    assert out_path.exists()

    df: pl.DataFrame = pl.read_parquet(out_path)

    # Cancelled, diverted, null ArrDelay, and duplicate rows removed -> 2 rows remain
    assert df.height == 2

    # No banned feature columns (other than target is_late) in cleaned output
    forbidden: set[str] = BANNED_FEATURE_COLUMNS - {TARGET_COLUMN}
    assert not (set(df.columns) & forbidden)

    # Dtypes
    assert df.schema["FlightDate"] == pl.Date
    assert df.schema["Year"] == pl.Int16
    assert df.schema["Month"] == pl.Int8
    assert df.schema["DayofMonth"] == pl.Int8
    assert df.schema["DayOfWeek"] == pl.Int8
    assert df.schema["Reporting_Airline"] == pl.String
    assert df.schema["Origin"] == pl.String
    assert df.schema["Dest"] == pl.String
    assert df.schema["CRSDepTime"] == pl.Int16
    assert df.schema["CRSArrTime"] == pl.Int16
    assert df.schema["crs_dep_hour"] == pl.Int8
    assert df.schema["crs_arr_hour"] == pl.Int8
    assert df.schema["CRSElapsedTime"] == pl.Float32
    assert df.schema["Distance"] == pl.Float32
    assert df.schema["is_late"] == pl.Int8

    # Sorted by FlightDate: row 0 is 2023-01-05 (ArrDelay 14 -> 0),
    # row 1 is 2023-01-06 (ArrDelay 15 -> 1)
    row0 = df.row(0, named=True)
    row1 = df.row(1, named=True)

    assert row0["FlightDate"] == date(2023, 1, 5)
    assert row0["is_late"] == 0
    assert row0["crs_dep_hour"] == 14
    assert row0["crs_arr_hour"] == 16

    assert row1["FlightDate"] == date(2023, 1, 6)
    assert row1["is_late"] == 1
    assert row1["crs_dep_hour"] == 0
    assert row1["crs_arr_hour"] == 0


def test_download_skips_existing_csv(tmp_path: Path) -> None:
    """Verify download() returns immediately when a non-empty CSV already exists."""
    raw_dir: Path = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    csv_path: Path = raw_dir / expected_csv_filename(2023, 1)
    csv_path.write_text("FlightDate\n2023-01-01\n", encoding="utf-8")

    with patch("flightdelay.ingest.bts.urllib.request.urlopen") as mock_open:
        result: Path = download(2023, 1, raw_dir=raw_dir)
        mock_open.assert_not_called()

    assert result == csv_path


def test_download_extracts_existing_zip(tmp_path: Path) -> None:
    """Verify download() extracts an existing non-empty ZIP without network access."""
    raw_dir: Path = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    zip_path: Path = (
        raw_dir / "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2023_1.zip"
    )
    with zipfile.ZipFile(zip_path, mode="w") as zf:
        zf.writestr("inner.csv", "FlightDate\n2023-01-01\n")

    with patch("flightdelay.ingest.bts.urllib.request.urlopen") as mock_open:
        result: Path = download(2023, 1, raw_dir=raw_dir)
        mock_open.assert_not_called()

    assert result == raw_dir / expected_csv_filename(2023, 1)
    assert result.exists()
    assert "2023-01-01" in result.read_text(encoding="utf-8")


def test_download_retries_and_raises_helpful_error(tmp_path: Path) -> None:
    """Verify download() retries 3 times and raises a clear manual-placement error."""
    raw_dir: Path = tmp_path / "raw"

    with (
        patch(
            "flightdelay.ingest.bts.urllib.request.urlopen",
            side_effect=urllib.error.URLError("network unreachable"),
        ) as mock_open,
        patch("flightdelay.ingest.bts.time.sleep") as mock_sleep,
    ):
        with pytest.raises(RuntimeError, match="manually download"):
            download(2023, 1, raw_dir=raw_dir, max_retries=3, backoff_seconds=0.1)

    assert mock_open.call_count == 3
    assert mock_sleep.call_count == 2


def test_run_ingest_skip_download_merges_and_writes_report(tmp_path: Path) -> None:
    """Verify run_ingest(..., skip_download=True) merges months and writes data_report.md."""
    raw_dir: Path = tmp_path / "raw"
    interim_dir: Path = tmp_path / "interim"
    processed_path: Path = tmp_path / "processed" / "flights.parquet"
    report_path: Path = tmp_path / "docs" / "data_report.md"
    raw_dir.mkdir(parents=True)

    _write_synthetic_bts_csv(raw_dir / expected_csv_filename(2023, 1))

    summary = run_ingest(
        start="2023-01",
        end="2023-01",
        skip_download=True,
        raw_dir=raw_dir,
        interim_dir=interim_dir,
        processed_path=processed_path,
        report_path=report_path,
    )

    assert summary.total_rows == 2
    assert summary.months_processed == 1
    assert processed_path.exists()
    assert report_path.exists()
    report_text: str = report_path.read_text(encoding="utf-8")
    assert "Rows and Late Rate per Month" in report_text
    assert "Null Rate per Column" in report_text
