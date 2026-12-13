"""CLI entrypoint for ``python -m flightdelay.ingest``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from flightdelay.ingest.bts import IngestSummary, run_ingest


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the BTS ingestion CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m flightdelay.ingest",
        description="Download, clean, and merge US BTS On-Time Performance data.",
    )
    parser.add_argument(
        "--start",
        required=True,
        help="Start month in YYYY-MM format (inclusive).",
    )
    parser.add_argument(
        "--end",
        required=True,
        help="End month in YYYY-MM format (inclusive).",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip HTTP download and read existing CSVs from data/raw/.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ingestion CLI and print the generated data-quality report."""
    args: argparse.Namespace = build_parser().parse_args(argv)
    summary: IngestSummary = run_ingest(
        start=args.start,
        end=args.end,
        skip_download=args.skip_download,
    )
    print(summary.report_path.read_text(encoding="utf-8"))
    print(
        f"Wrote {summary.total_rows:,} rows across {summary.months_processed} month(s) "
        f"to {summary.processed_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
