"""US BTS On-Time Performance ingestion, cleaning, and monthly merge pipeline."""

from __future__ import annotations

import re
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from flightdelay.constants import BANNED_FEATURE_COLUMNS, FILTER_ONLY_COLUMNS, TARGET_COLUMN

BTS_PREZIP_URL_TEMPLATE: str = (
    "https://transtats.bts.gov/PREZIP/"
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
)
BTS_ARCHIVE_TEMPLATE: str = (
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
)
BTS_CSV_TEMPLATE: str = (
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.csv"
)

RAW_KEEP_COLUMNS: tuple[str, ...] = (
    "FlightDate",
    "Year",
    "Month",
    "DayofMonth",
    "DayOfWeek",
    "Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
    "CRSArrTime",
    "CRSElapsedTime",
    "Distance",
    "Cancelled",
    "Diverted",
    "ArrDelay",
)

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
DEFAULT_RAW_DIR: Path = REPO_ROOT / "data/raw"
DEFAULT_INTERIM_DIR: Path = REPO_ROOT / "data/interim"
DEFAULT_PROCESSED_PATH: Path = REPO_ROOT / "data/processed/flights.parquet"
DEFAULT_REPORT_PATH: Path = REPO_ROOT / "docs/data_report.md"


@dataclass(frozen=True)
class IngestSummary:
    """Summary of a multi-month ingestion run."""

    processed_path: Path
    report_path: Path
    total_rows: int
    months_processed: int


def expected_csv_filename(year: int, month: int) -> str:
    """Return the expected raw CSV filename for a given year and month."""
    return BTS_CSV_TEMPLATE.format(year=year, month=month)


def _extract_csv_from_zip(zip_path: Path, csv_path: Path) -> Path:
    """Extract the first CSV member from a BTS zip archive to ``csv_path``."""
    with zipfile.ZipFile(zip_path, mode="r") as zf:
        csv_members: list[str] = [
            name for name in zf.namelist() if name.lower().endswith(".csv")
        ]
        if not csv_members:
            raise RuntimeError(f"No CSV file found inside BTS archive: {zip_path}")
        member: str = csv_members[0]
        tmp_csv: Path = csv_path.with_suffix(".csv.part")
        with zf.open(member, mode="r") as src, tmp_csv.open("wb") as dst:
            while True:
                chunk: bytes = src.read(1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)
        tmp_csv.replace(csv_path)
    return csv_path


def download(
    year: int,
    month: int,
    raw_dir: Path = DEFAULT_RAW_DIR,
    max_retries: int = 3,
    backoff_seconds: float = 1.0,
) -> Path:
    """Download raw US BTS On-Time Performance data for a given year and month.

    Streams the monthly PREZIP archive to ``raw_dir``, retries with exponential
    backoff on transient errors, skips downloading if a non-empty CSV or ZIP
    already exists, and extracts the CSV.

    Args:
        year: Calendar year (e.g., 2023).
        month: Calendar month (1..12).
        raw_dir: Directory where raw archives and CSVs are stored.
        max_retries: Maximum number of download attempts.
        backoff_seconds: Base delay in seconds between retry attempts.

    Returns:
        Path to the extracted raw CSV file under ``raw_dir``.

    Raises:
        ValueError: If ``month`` is not in ``1..12``.
        RuntimeError: If downloading or extracting fails after all retries.
    """
    if not 1 <= month <= 12:
        raise ValueError(f"month must be between 1 and 12, got {month}")

    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path: Path = raw_dir / expected_csv_filename(year, month)
    zip_path: Path = raw_dir / BTS_ARCHIVE_TEMPLATE.format(year=year, month=month)

    if csv_path.exists() and csv_path.stat().st_size > 0:
        return csv_path

    if zip_path.exists() and zip_path.stat().st_size > 0:
        return _extract_csv_from_zip(zip_path, csv_path)

    url: str = BTS_PREZIP_URL_TEMPLATE.format(year=year, month=month)
    tmp_zip: Path = zip_path.with_suffix(".zip.part")
    last_error: Exception | None = None

    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "flightdelay-ingest/0.1"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp, tmp_zip.open("wb") as dst:
                while True:
                    chunk: bytes = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
            if tmp_zip.stat().st_size == 0:
                raise RuntimeError(f"Downloaded empty archive from {url}")
            tmp_zip.replace(zip_path)
            return _extract_csv_from_zip(zip_path, csv_path)
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError) as exc:
            last_error = exc
            if tmp_zip.exists():
                tmp_zip.unlink()
            if attempt < max_retries - 1:
                time.sleep(backoff_seconds * (2**attempt))

    raise RuntimeError(
        f"Failed to download BTS data for {year}-{month:02d} from {url} "
        f"after {max_retries} attempts ({last_error}). "
        f"You can manually download the archive and place the extracted CSV at: {csv_path}"
    ) from last_error


def _infer_year_month(df: pl.DataFrame, raw_path: Path) -> tuple[int, int]:
    """Infer (year, month) from the cleaned DataFrame or raw filename."""
    if df.height > 0:
        return int(df["Year"][0]), int(df["Month"][0])
    match = re.search(r"(\d{4})[_-](\d{1,2})", raw_path.stem)
    if match:
        return int(match.group(1)), int(match.group(2))
    raise ValueError(f"Unable to infer year and month from empty dataset or path: {raw_path}")


def clean(raw_path: Path, interim_dir: Path = DEFAULT_INTERIM_DIR) -> Path:
    """Validate, filter, type-cast, deduplicate, and persist raw BTS CSV to Parquet.

    Args:
        raw_path: Path to the raw BTS CSV file under ``data/raw/``.
        interim_dir: Directory where cleaned monthly Parquet files are written.

    Returns:
        Path to the cleaned ``flights_YYYY_MM.parquet`` file.

    Raises:
        FileNotFoundError: If ``raw_path`` does not exist.
        ValueError: If required columns are missing or cleaned data fails validation.
    """
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw CSV not found: {raw_path}")

    interim_dir.mkdir(parents=True, exist_ok=True)

    lf: pl.LazyFrame = pl.scan_csv(
        raw_path,
        null_values=["", "NA", "null", "NULL"],
        ignore_errors=False,
    )
    available_cols: set[str] = set(lf.collect_schema().names())
    missing_cols: list[str] = [col for col in RAW_KEEP_COLUMNS if col not in available_cols]
    if missing_cols:
        raise ValueError(f"Missing required BTS columns in {raw_path}: {missing_cols}")

    flight_date_expr: pl.Expr = (
        pl.col("FlightDate").cast(pl.String).str.to_date(format="%Y-%m-%d", strict=True)
    )

    cleaned_lf: pl.LazyFrame = (
        lf.select(list(RAW_KEEP_COLUMNS))
        .filter(
            (pl.col("Cancelled").cast(pl.Float64).fill_null(0.0) != 1.0)
            & (pl.col("Diverted").cast(pl.Float64).fill_null(0.0) != 1.0)
            & pl.col("ArrDelay").is_not_null()
        )
        .drop(list(FILTER_ONLY_COLUMNS))
        .with_columns(
            [
                flight_date_expr.alias("FlightDate"),
                pl.col("Year").cast(pl.Int16),
                pl.col("Month").cast(pl.Int8),
                pl.col("DayofMonth").cast(pl.Int8),
                pl.col("DayOfWeek").cast(pl.Int8),
                pl.col("Reporting_Airline").cast(pl.String).str.strip_chars(),
                pl.col("Origin").cast(pl.String).str.strip_chars(),
                pl.col("Dest").cast(pl.String).str.strip_chars(),
                pl.col("CRSDepTime").cast(pl.Int16),
                pl.col("CRSArrTime").cast(pl.Int16),
                ((pl.col("CRSDepTime").cast(pl.Int32) // 100) % 24)
                .cast(pl.Int8)
                .alias("crs_dep_hour"),
                ((pl.col("CRSArrTime").cast(pl.Int32) // 100) % 24)
                .cast(pl.Int8)
                .alias("crs_arr_hour"),
                pl.col("CRSElapsedTime").cast(pl.Float32),
                pl.col("Distance").cast(pl.Float32),
                (pl.col("ArrDelay").cast(pl.Float64) >= 15.0)
                .cast(pl.Int8)
                .alias(TARGET_COLUMN),
            ]
        )
        .drop("ArrDelay")
        .filter(
            (pl.col("Distance") > 0.0)
            & pl.col("crs_dep_hour").is_between(0, 23)
            & pl.col("crs_arr_hour").is_between(0, 23)
        )
        .unique()
        .sort(["FlightDate", "CRSDepTime", "Reporting_Airline", "Origin", "Dest"])
    )

    df: pl.DataFrame = cleaned_lf.collect()

    forbidden_present: set[str] = (set(df.columns) & BANNED_FEATURE_COLUMNS) - {TARGET_COLUMN}
    if forbidden_present:
        raise ValueError(f"Banned columns present in cleaned output: {sorted(forbidden_present)}")

    if df.height > 0:
        if (df["Distance"] <= 0).any():
            raise ValueError("Cleaned data contains non-positive Distance values.")
        if not df["crs_dep_hour"].is_between(0, 23).all():
            raise ValueError("Cleaned data contains crs_dep_hour outside 0..23.")
        if not df["crs_arr_hour"].is_between(0, 23).all():
            raise ValueError("Cleaned data contains crs_arr_hour outside 0..23.")

    year, month = _infer_year_month(df, raw_path)
    out_path: Path = interim_dir / f"flights_{year:04d}_{month:02d}.parquet"
    df.write_parquet(out_path)
    return out_path


def _parse_year_month(value: str) -> tuple[int, int]:
    """Parse a YYYY-MM string into a (year, month) tuple."""
    match = re.fullmatch(r"(\d{4})-(\d{2})", value.strip())
    if not match:
        raise ValueError(f"Expected YYYY-MM format, got: {value!r}")
    year, month = int(match.group(1)), int(match.group(2))
    if not 1 <= month <= 12:
        raise ValueError(f"Month must be 01..12, got: {value!r}")
    return year, month


def iter_months(start: str, end: str) -> list[tuple[int, int]]:
    """Return an inclusive list of (year, month) tuples from ``start`` to ``end``."""
    start_y, start_m = _parse_year_month(start)
    end_y, end_m = _parse_year_month(end)
    if (start_y, start_m) > (end_y, end_m):
        raise ValueError(f"start ({start}) must be <= end ({end})")

    months: list[tuple[int, int]] = []
    cur_y, cur_m = start_y, start_m
    while (cur_y, cur_m) <= (end_y, end_m):
        months.append((cur_y, cur_m))
        if cur_m == 12:
            cur_y += 1
            cur_m = 1
        else:
            cur_m += 1
    return months


def build_data_report(df: pl.DataFrame) -> str:
    """Generate a Markdown data-quality report for a merged cleaned flights table."""
    monthly: pl.DataFrame = (
        df.group_by(["Year", "Month"])
        .agg(
            [
                pl.len().alias("rows"),
                pl.col(TARGET_COLUMN).mean().alias("late_rate"),
            ]
        )
        .sort(["Year", "Month"])
    )

    lines: list[str] = [
        "# Flight Delay Predictor — Data Quality Report",
        "",
        f"- **Total Rows**: {df.height:,}",
        f"- **Date Range**: {df['FlightDate'].min()} to {df['FlightDate'].max()}",
        "",
        "## Rows and Late Rate per Month",
        "",
        "| Year | Month | Rows | Late Rate (`is_late == 1`) |",
        "| --- | --- | ---: | ---: |",
    ]
    for row in monthly.iter_rows(named=True):
        late_pct: float = float(row["late_rate"]) * 100.0 if row["late_rate"] is not None else 0.0
        lines.append(
            f"| {row['Year']} | {row['Month']:02d} | {row['rows']:,} | {late_pct:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Null Rate per Column",
            "",
            "| Column | Dtype | Null Count | Null Rate |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    total: int = max(df.height, 1)
    for col_name in df.columns:
        null_count: int = int(df[col_name].null_count())
        null_rate: float = (null_count / total) * 100.0
        lines.append(
            f"| `{col_name}` | `{df.schema[col_name]}` | {null_count:,} | {null_rate:.4f}% |"
        )

    lines.append("")
    return "\n".join(lines)


def run_ingest(
    start: str,
    end: str,
    skip_download: bool = False,
    raw_dir: Path = DEFAULT_RAW_DIR,
    interim_dir: Path = DEFAULT_INTERIM_DIR,
    processed_path: Path = DEFAULT_PROCESSED_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> IngestSummary:
    """Download (optional), clean, merge, and report on a range of BTS months."""
    months: list[tuple[int, int]] = iter_months(start, end)
    interim_paths: list[Path] = []

    for year, month in months:
        if skip_download:
            raw_path: Path = raw_dir / expected_csv_filename(year, month)
            if not raw_path.exists():
                raise FileNotFoundError(
                    f"--skip-download was set, but expected CSV is missing: {raw_path}"
                )
        else:
            raw_path = download(year, month, raw_dir=raw_dir)
        interim_paths.append(clean(raw_path, interim_dir=interim_dir))

    merged: pl.DataFrame = (
        pl.concat([pl.scan_parquet(p) for p in interim_paths])
        .sort(["FlightDate", "CRSDepTime", "Reporting_Airline", "Origin", "Dest"])
        .collect()
    )

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    merged.write_parquet(processed_path)

    report_md: str = build_data_report(merged)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")

    return IngestSummary(
        processed_path=processed_path,
        report_path=report_path,
        total_rows=merged.height,
        months_processed=len(months),
    )
