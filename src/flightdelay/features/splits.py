"""Chronological date-based dataset splitting (no random splits)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import polars as pl


@dataclass(frozen=True)
class SplitConfig:
    """Inclusive date boundaries for chronological train/val/test splits."""

    train_start: date
    train_end: date
    test_start: date
    test_end: date
    val_start: date | None = None
    val_end: date | None = None


@dataclass(frozen=True)
class SplitResult:
    """Chronologically partitioned DataFrames."""

    train: pl.DataFrame
    val: pl.DataFrame | None
    test: pl.DataFrame


DEFAULT_SPLIT_CONFIG: SplitConfig = SplitConfig(
    train_start=date(2023, 1, 1),
    train_end=date(2024, 6, 30),
    val_start=date(2024, 7, 1),
    val_end=date(2024, 9, 30),
    test_start=date(2024, 10, 1),
    test_end=date(2024, 12, 31),
)

SAMPLE_SPLIT_CONFIG: SplitConfig = SplitConfig(
    train_start=date(2023, 1, 1),
    train_end=date(2023, 2, 28),
    val_start=None,
    val_end=None,
    test_start=date(2023, 3, 1),
    test_end=date(2023, 3, 31),
)


def _validate_split_config(config: SplitConfig) -> None:
    """Ensure split date boundaries are strictly chronological and non-overlapping."""
    if config.train_start > config.train_end:
        raise ValueError("train_start must be <= train_end")
    if config.test_start > config.test_end:
        raise ValueError("test_start must be <= test_end")

    has_val_start: bool = config.val_start is not None
    has_val_end: bool = config.val_end is not None
    if has_val_start != has_val_end:
        raise ValueError("val_start and val_end must both be set or both be None")

    if config.val_start is not None and config.val_end is not None:
        if config.val_start > config.val_end:
            raise ValueError("val_start must be <= val_end")
        if not (config.train_end < config.val_start):
            raise ValueError("train_end must be strictly before val_start")
        if not (config.val_end < config.test_start):
            raise ValueError("val_end must be strictly before test_start")
    elif not (config.train_end < config.test_start):
        raise ValueError("train_end must be strictly before test_start")


def split_by_date(
    df: pl.DataFrame,
    config: SplitConfig = DEFAULT_SPLIT_CONFIG,
) -> SplitResult:
    """Split ``df`` chronologically by ``FlightDate`` without overlap.

    Args:
        df: Cleaned flights DataFrame containing a ``FlightDate`` column.
        config: Chronological split configuration.

    Returns:
        ``SplitResult`` containing ``train``, optional ``val``, and ``test`` DataFrames.
    """
    _validate_split_config(config)

    train_df: pl.DataFrame = df.filter(
        pl.col("FlightDate").is_between(config.train_start, config.train_end)
    )
    test_df: pl.DataFrame = df.filter(
        pl.col("FlightDate").is_between(config.test_start, config.test_end)
    )

    val_df: pl.DataFrame | None = None
    if config.val_start is not None and config.val_end is not None:
        val_df = df.filter(pl.col("FlightDate").is_between(config.val_start, config.val_end))

    if train_df.height > 0 and test_df.height > 0:
        train_max: date = train_df["FlightDate"].max()  # type: ignore[assignment]
        test_min: date = test_df["FlightDate"].min()  # type: ignore[assignment]
        if val_df is not None and val_df.height > 0:
            val_min: date = val_df["FlightDate"].min()  # type: ignore[assignment]
            val_max: date = val_df["FlightDate"].max()  # type: ignore[assignment]
            assert train_max < val_min <= val_max < test_min, (
                f"Chronological split violated: train_max={train_max}, "
                f"val=[{val_min}, {val_max}], test_min={test_min}"
            )
        else:
            assert train_max < test_min, (
                f"Chronological split violated: train_max={train_max}, test_min={test_min}"
            )

    return SplitResult(train=train_df, val=val_df, test=test_df)
