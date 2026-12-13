"""CLI entrypoint for ``python -m flightdelay.features --config default|sample``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from flightdelay.constants import TARGET_COLUMN
from flightdelay.features.build import build_features, build_train_features
from flightdelay.features.lookups import save_lookups
from flightdelay.features.splits import (
    DEFAULT_SPLIT_CONFIG,
    SAMPLE_SPLIT_CONFIG,
    SplitConfig,
    SplitResult,
    split_by_date,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
DEFAULT_FLIGHTS_PATH: Path = REPO_ROOT / "data/processed/flights.parquet"
DEFAULT_PROCESSED_DIR: Path = REPO_ROOT / "data/processed"
DEFAULT_LOOKUPS_PATH: Path = REPO_ROOT / "artifacts/lookups.json"


def _summarize_split(name: str, x_df: pl.DataFrame, y_ser: pl.Series) -> None:
    """Print row count and target late rate for a split."""
    late_rate: float = float(y_ser.mean()) * 100.0 if y_ser.len() > 0 else 0.0
    print(f"Split '{name}': {x_df.height:,} rows | late rate = {late_rate:.2f}%")


def run_features(
    config_name: str,
    flights_path: Path = DEFAULT_FLIGHTS_PATH,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    lookups_path: Path = DEFAULT_LOOKUPS_PATH,
) -> None:
    """Split cleaned flights, build train/val/test features, and persist outputs."""
    if not flights_path.exists():
        raise FileNotFoundError(f"Cleaned flights parquet not found: {flights_path}")

    split_cfg: SplitConfig = (
        DEFAULT_SPLIT_CONFIG if config_name == "default" else SAMPLE_SPLIT_CONFIG
    )
    df: pl.DataFrame = pl.read_parquet(flights_path)
    splits: SplitResult = split_by_date(df, split_cfg)

    processed_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train, lookups_full = build_train_features(splits.train)
    x_train.with_columns(y_train.alias(TARGET_COLUMN)).write_parquet(
        processed_dir / "features_train.parquet"
    )
    save_lookups(lookups_full, lookups_path)

    _summarize_split("train", x_train, y_train)

    if splits.val is not None:
        x_val, y_val = build_features(splits.val, lookups_full)
        assert y_val is not None
        x_val.with_columns(y_val.alias(TARGET_COLUMN)).write_parquet(
            processed_dir / "features_val.parquet"
        )
        _summarize_split("val", x_val, y_val)

    x_test, y_test = build_features(splits.test, lookups_full)
    assert y_test is not None
    x_test.with_columns(y_test.alias(TARGET_COLUMN)).write_parquet(
        processed_dir / "features_test.parquet"
    )
    _summarize_split("test", x_test, y_test)

    print("\nFeatures & Dtypes (and Train Null Rates):")
    total: int = max(x_train.height, 1)
    for col in x_train.columns:
        null_pct: float = (int(x_train[col].null_count()) / total) * 100.0
        print(f"  - {col:<24} {str(x_train.schema[col]):<10} null={null_pct:.4f}%")

    size_kb: float = lookups_path.stat().st_size / 1024.0
    print(f"\nSaved lookups to {lookups_path} ({size_kb:.1f} KB)")


def build_parser() -> argparse.ArgumentParser:
    """Create argument parser for the features CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m flightdelay.features",
        description="Build train/val/test feature tables and runtime lookups.",
    )
    parser.add_argument(
        "--config",
        choices=("default", "sample"),
        default="default",
        help="Chronological split configuration to use.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the feature engineering CLI."""
    args: argparse.Namespace = build_parser().parse_args(argv)
    run_features(config_name=args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
