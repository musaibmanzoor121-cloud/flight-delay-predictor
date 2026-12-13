"""Contract tests verifying leakage-column guardrails and stub importability."""

import importlib


def test_feature_columns_contain_no_banned_leakage_columns() -> None:
    """Verify FEATURE_COLUMNS has zero overlap with banned or filter-only columns."""
    from flightdelay.constants import BANNED_FEATURE_COLUMNS, FILTER_ONLY_COLUMNS
    from flightdelay.features import FEATURE_COLUMNS

    forbidden: frozenset[str] = BANNED_FEATURE_COLUMNS | FILTER_ONLY_COLUMNS
    overlap: set[str] = set(FEATURE_COLUMNS) & forbidden
    assert not overlap, f"Leakage columns found in FEATURE_COLUMNS: {sorted(overlap)}"


def test_filter_only_columns_are_also_banned_from_features() -> None:
    """Verify every FILTER_ONLY_COLUMNS member is also in BANNED_FEATURE_COLUMNS."""
    from flightdelay.constants import BANNED_FEATURE_COLUMNS, FILTER_ONLY_COLUMNS

    assert FILTER_ONLY_COLUMNS <= BANNED_FEATURE_COLUMNS


def test_all_stubs_are_importable() -> None:
    """Verify all package modules, stubs, and API schemas import cleanly."""
    module_names: tuple[str, ...] = (
        "flightdelay.constants",
        "flightdelay.schemas",
        "flightdelay.ingest",
        "flightdelay.features",
        "flightdelay.train",
        "flightdelay.evaluate",
        "flightdelay.predict",
        "api.schemas",
    )
    for name in module_names:
        module = importlib.import_module(name)
        assert module is not None

    from api.schemas import FlightInput, HealthResponse, MetaResponse, PredictionOutput
    from flightdelay.evaluate import compute_metrics, expected_calibration_error
    from flightdelay.features import FEATURE_COLUMNS, build_features
    from flightdelay.ingest import clean, download
    from flightdelay.predict import Predictor
    from flightdelay.train import TrainConfig, TrainResult, train

    assert all(
        obj is not None
        for obj in (
            FlightInput,
            HealthResponse,
            MetaResponse,
            PredictionOutput,
            compute_metrics,
            expected_calibration_error,
            FEATURE_COLUMNS,
            build_features,
            clean,
            download,
            Predictor,
            TrainConfig,
            TrainResult,
            train,
        )
    )
