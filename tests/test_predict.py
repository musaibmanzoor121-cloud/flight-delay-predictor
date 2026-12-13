"""Unit and runtime-isolation tests for flightdelay.predict (synthetic artifacts)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest

from flightdelay.constants import TARGET_COLUMN
from flightdelay.features import FEATURE_COLUMNS, build_features, build_train_features
from flightdelay.features.lookups import save_lookups
from flightdelay.predict import (
    InvalidDepartureTimeError,
    InvalidFlightDateError,
    Predictor,
    UnknownAirlineError,
    UnknownAirportError,
    UnknownRouteError,
)
from flightdelay.schemas import FlightInput
from flightdelay.train.trainer import DEFAULT_LGB_PARAMS, prepare_lgb_matrix


def _build_synthetic_artifacts(tmp_path: Path) -> Path:
    """Create minimal synthetic model.lgb, lookups.json, calibrator.json, train_config.json."""
    rng = np.random.default_rng(42)
    n = 120
    airlines = np.array(["AA", "DL"])
    routes = [("JFK", "LAX", 2475.0, 360.0), ("ATL", "ORD", 606.0, 120.0)]
    rows: list[dict[str, object]] = []
    for i in range(n):
        orig, dest, dist, elapsed = routes[i % 2]
        dep_h = int(rng.integers(6, 22))
        arr_h = (dep_h + round(elapsed / 60.0)) % 24
        day = (i % 27) + 1
        month = 1 if i < 60 else 2
        rows.append(
            {
                "FlightDate": date(2023, month, day),
                "Year": 2023,
                "Month": month,
                "DayofMonth": day,
                "DayOfWeek": (day % 7) + 1,
                "Reporting_Airline": str(airlines[i % 2]),
                "Origin": orig,
                "Dest": dest,
                "CRSDepTime": dep_h * 100,
                "CRSArrTime": arr_h * 100,
                "crs_dep_hour": dep_h,
                "crs_arr_hour": arr_h,
                "CRSElapsedTime": elapsed,
                "Distance": dist,
                "is_late": int(dep_h >= 16 or (i % 5 == 0)),
            }
        )

    df = pl.DataFrame(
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
    x_tr, y_tr, lookups = build_train_features(df)
    x_pd = prepare_lgb_matrix(x_tr, lookups, FEATURE_COLUMNS)
    params = dict(DEFAULT_LGB_PARAMS)
    params.update({"min_data_in_leaf": 5, "seed": 42})
    dtrain = lgb.Dataset(
        x_pd,
        label=y_tr.to_numpy().astype(np.int8),
        categorical_feature=["airline", "origin", "dest"],
        free_raw_data=False,
    )
    booster = lgb.train(params, dtrain, num_boost_round=15)

    art_dir = tmp_path / "artifacts"
    art_dir.mkdir(parents=True)
    booster.save_model(str(art_dir / "model.lgb"))
    save_lookups(lookups, art_dir / "lookups.json")
    (art_dir / "calibrator.json").write_text(
        json.dumps({"method": "identity", "x_thresholds": [0.0, 1.0], "y_values": [0.0, 1.0]}),
        encoding="utf-8",
    )
    (art_dir / "train_config.json").write_text(
        json.dumps(
            {
                "config_name": "sample",
                "feature_columns": list(FEATURE_COLUMNS),
                "target": TARGET_COLUMN,
            }
        ),
        encoding="utf-8",
    )
    return art_dir


def test_predict_output_reasons_latency_and_parity(tmp_path: Path) -> None:
    """Verify valid prediction, 3 sorted reasons, <100ms warm latency, and feature parity."""
    art_dir = _build_synthetic_artifacts(tmp_path)
    predictor = Predictor.load(art_dir)

    future_date = date.today() + timedelta(days=30)
    flight = FlightInput(
        airline="AA",
        origin="JFK",
        dest="LAX",
        flight_date=future_date,
        scheduled_dep_time="18:30",
    )

    out = predictor.predict(flight)
    assert 0.0 <= out.delay_probability <= 1.0
    assert out.risk_level in ("low", "moderate", "high")
    assert len(out.top_reasons) == 3

    strength_rank = {"large": 3, "moderate": 2, "small": 1}
    ranks = [strength_rank[r.strength] for r in out.top_reasons]
    assert ranks == sorted(ranks, reverse=True)
    valid_themes = {"time_of_day", "route_and_airports", "airline", "season_and_holidays"}
    for reason in out.top_reasons:
        assert reason.theme in valid_themes
        assert reason.direction in ("raises", "lowers")
        assert "day_of_month" not in reason.text
        for feat in FEATURE_COLUMNS:
            assert feat not in reason.text

    # Feature parity with build_features
    row_df, _ = predictor.build_serving_row(flight)
    x_pred, _ = build_features(row_df, predictor.lookups, feature_columns=predictor.feature_columns)
    equiv_df = pl.DataFrame(
        {
            "FlightDate": [future_date],
            "Reporting_Airline": ["AA"],
            "Origin": ["JFK"],
            "Dest": ["LAX"],
            "crs_dep_hour": [18],
            "crs_arr_hour": [(18 + round(360.0 / 60.0)) % 24],
            "CRSElapsedTime": [360.0],
            "Distance": [2475.0],
        }
    )
    x_equiv, _ = build_features(
        equiv_df, predictor.lookups, feature_columns=predictor.feature_columns
    )
    assert x_pred.equals(x_equiv)

    # Warm latency < 100 ms
    t0 = time.perf_counter()
    _ = predictor.predict(flight)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 100.0, f"Warm predict took {elapsed_ms:.2f} ms"


def test_predict_validation_errors(tmp_path: Path) -> None:
    """Verify typed ValueError subclasses for unknown codes, past date, and bad time."""
    art_dir = _build_synthetic_artifacts(tmp_path)
    predictor = Predictor.load(art_dir)
    future_date = date.today() + timedelta(days=10)

    with pytest.raises(UnknownAirlineError):
        predictor.predict(
            FlightInput(
                airline="ZZ",
                origin="JFK",
                dest="LAX",
                flight_date=future_date,
                scheduled_dep_time="12:00",
            )
        )

    with pytest.raises(UnknownAirportError):
        predictor.predict(
            FlightInput(
                airline="AA",
                origin="XXX",
                dest="LAX",
                flight_date=future_date,
                scheduled_dep_time="12:00",
            )
        )

    with pytest.raises(UnknownRouteError):
        predictor.predict(
            FlightInput(
                airline="AA",
                origin="JFK",
                dest="ORD",
                flight_date=future_date,
                scheduled_dep_time="12:00",
            )
        )

    with pytest.raises(InvalidFlightDateError):
        predictor.predict(
            FlightInput(
                airline="AA",
                origin="JFK",
                dest="LAX",
                flight_date=date(2020, 1, 1),
                scheduled_dep_time="12:00",
            )
        )

    with pytest.raises(InvalidDepartureTimeError):
        predictor.predict(
            FlightInput(
                airline="AA",
                origin="JFK",
                dest="LAX",
                flight_date=future_date,
                scheduled_dep_time="25:99",
            )
        )


def test_runtime_does_not_import_dev_packages(tmp_path: Path) -> None:
    """Verify Predictor.load + predict never imports sklearn, shap, holidays, or matplotlib."""
    art_dir = _build_synthetic_artifacts(tmp_path)
    future_iso = (date.today() + timedelta(days=10)).isoformat()
    code = (
        "import sys; "
        "from datetime import date; "
        "from pathlib import Path; "
        "from flightdelay.predict import Predictor; "
        "from flightdelay.schemas import FlightInput; "
        f"p = Predictor.load(Path({str(art_dir)!r})); "
        f"p.predict(FlightInput(airline='AA', origin='JFK', dest='LAX', "
        f"flight_date=date.fromisoformat({future_iso!r}), scheduled_dep_time='18:30')); "
        "banned = {'sklearn', 'shap', 'holidays', 'matplotlib'} & set(sys.modules); "
        "assert not banned, f'Banned runtime imports: {banned}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
