"""Unit and sanity tests for flightdelay.evaluate and flightdelay.train."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest

from flightdelay.constants import TARGET_COLUMN
from flightdelay.evaluate import expected_calibration_error
from flightdelay.features import FEATURE_COLUMNS, build_features, build_train_features
from flightdelay.features.lookups import save_lookups
from flightdelay.features.splits import SAMPLE_SPLIT_CONFIG
from flightdelay.train import (
    TrainConfig,
    apply_calibrator,
    fit_isotonic_calibrator,
    prepare_lgb_matrix,
    train,
)


def _make_synthetic_dataset(n_train: int = 300, n_test: int = 300, seed: int = 42) -> tuple[
    pl.DataFrame, pl.DataFrame
]:
    """Generate synthetic train and test cleaned-schema DataFrames."""
    rng = np.random.default_rng(seed)
    airlines = np.array(["DL", "AA", "UA", "WN"])
    airports = np.array(["ATL", "LAX", "ORD", "DFW", "DEN"])

    def _build_split(n: int, month: int) -> pl.DataFrame:
        orig_idx = rng.integers(0, len(airports), size=n)
        dest_idx = (orig_idx + rng.integers(1, len(airports), size=n)) % len(airports)
        dep_hour = rng.integers(0, 24, size=n)
        arr_hour = (dep_hour + 2) % 24
        distance = rng.uniform(250.0, 2500.0, size=n).astype(np.float32)
        elapsed = (distance / 8.0 + 30.0).astype(np.float32)
        logit = -1.2 + 0.05 * (dep_hour - 12) + 0.0003 * (distance - 1000.0)
        prob = 1.0 / (1.0 + np.exp(-logit))
        is_late = (rng.random(n) < prob).astype(np.int8)
        days = rng.integers(1, 28, size=n)

        return pl.DataFrame(
            {
                "FlightDate": [date(2023, month, int(d)) for d in days],
                "Year": np.full(n, 2023, dtype=np.int16),
                "Month": np.full(n, month, dtype=np.int8),
                "DayofMonth": days.astype(np.int8),
                "DayOfWeek": ((days % 7) + 1).astype(np.int8),
                "Reporting_Airline": airlines[rng.integers(0, len(airlines), size=n)].tolist(),
                "Origin": airports[orig_idx].tolist(),
                "Dest": airports[dest_idx].tolist(),
                "CRSDepTime": (dep_hour * 100).astype(np.int16),
                "CRSArrTime": (arr_hour * 100).astype(np.int16),
                "crs_dep_hour": dep_hour.astype(np.int8),
                "crs_arr_hour": arr_hour.astype(np.int8),
                "CRSElapsedTime": elapsed,
                "Distance": distance,
                "is_late": is_late,
            }
        )

    train_df = pl.concat([_build_split(n_train // 2, 1), _build_split(n_train // 2, 2)])
    test_df = _build_split(n_test, 3)
    return train_df, test_df


def test_ece_perfect_vs_constant_wrong() -> None:
    """Verify ECE is ~0 for perfectly calibrated probs and large for wrong constant probs."""
    # Bin 1 (0.2): 2 positives out of 10 -> emp=0.2; Bin 2 (0.8): 8 positives out of 10 -> emp=0.8
    y_true = np.array([1, 1] + [0] * 8 + [1] * 8 + [0, 0], dtype=np.int8)
    y_prob_perfect = np.array([0.2] * 10 + [0.8] * 10, dtype=np.float64)
    assert expected_calibration_error(y_true, y_prob_perfect, n_bins=10) < 1e-9

    y_all_pos = np.ones(20, dtype=np.int8)
    y_all_zero_prob = np.zeros(20, dtype=np.float64)
    assert expected_calibration_error(y_all_pos, y_all_zero_prob, n_bins=10) == 1.0


def test_calibrator_json_monotonic_and_bounded() -> None:
    """Verify isotonic calibrator JSON is monotonic non-decreasing and bounded in [0, 1]."""
    rng = np.random.default_rng(7)
    probs = rng.uniform(0.0, 1.0, size=200)
    labels = (rng.random(200) < probs).astype(np.int8)

    cal = fit_isotonic_calibrator(labels, probs)
    y_vals = np.asarray(cal["y_values"], dtype=np.float64)
    assert np.all(np.diff(y_vals) >= -1e-12)
    assert np.all((y_vals >= 0.0) & (y_vals <= 1.0))

    grid = np.linspace(-0.1, 1.1, 50)
    mapped = apply_calibrator(grid, cal)
    assert np.all(np.diff(mapped) >= -1e-12)
    assert np.all((mapped >= 0.0) & (mapped <= 1.0))


def test_model_roundtrip_seed_reproducibility_and_pred_contrib(tmp_path: Path) -> None:
    """Verify save/load roundtrip, seed determinism, and pred_contrib == raw margin."""
    train_raw, test_raw = _make_synthetic_dataset(n_train=200, n_test=80, seed=11)
    x_tr, y_tr, lookups = build_train_features(train_raw)
    x_te, y_te = build_features(test_raw, lookups)
    assert y_te is not None

    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True)
    x_tr.with_columns(y_tr.alias(TARGET_COLUMN)).write_parquet(proc_dir / "features_train.parquet")
    x_te.with_columns(y_te.alias(TARGET_COLUMN)).write_parquet(proc_dir / "features_test.parquet")

    art1 = tmp_path / "art1"
    art1.mkdir()
    save_lookups(lookups, art1 / "lookups.json")

    art2 = tmp_path / "art2"
    art2.mkdir()
    save_lookups(lookups, art2 / "lookups.json")

    cfg1 = TrainConfig(
        config_name="sample",
        processed_dir=proc_dir,
        artifacts_dir=art1,
        figures_dir=tmp_path / "fig1",
        model_card_path=tmp_path / "MC1.md",
        split_config=SAMPLE_SPLIT_CONFIG,
        sample_boost_rounds=25,
        random_seed=42,
    )
    cfg2 = TrainConfig(
        config_name="sample",
        processed_dir=proc_dir,
        artifacts_dir=art2,
        figures_dir=tmp_path / "fig2",
        model_card_path=tmp_path / "MC2.md",
        split_config=SAMPLE_SPLIT_CONFIG,
        sample_boost_rounds=25,
        random_seed=42,
    )

    res1 = train(cfg1)
    res2 = train(cfg2)

    x_te_pd = prepare_lgb_matrix(x_te.select(list(FEATURE_COLUMNS)), lookups)
    b1 = lgb.Booster(model_file=str(res1.model_path))
    b2 = lgb.Booster(model_file=str(res2.model_path))

    p1 = np.asarray(b1.predict(x_te_pd), dtype=np.float64)
    p2 = np.asarray(b2.predict(x_te_pd), dtype=np.float64)
    assert np.allclose(p1, p2, atol=1e-12)

    contribs = np.asarray(b1.predict(x_te_pd, pred_contrib=True), dtype=np.float64)
    raw_margin = np.asarray(b1.predict(x_te_pd, raw_score=True), dtype=np.float64)
    assert contribs.shape == (len(x_te_pd), len(FEATURE_COLUMNS) + 1)
    assert np.allclose(contribs.sum(axis=1), raw_margin, atol=1e-5)


def test_label_shuffle_sanity(tmp_path: Path) -> None:
    """Verify training on shuffled labels yields ~0.50 AUC on held-out test split."""
    train_raw, test_raw = _make_synthetic_dataset(n_train=1200, n_test=1200, seed=99)
    rng = np.random.default_rng(123)
    shuffled_y = rng.permutation(train_raw[TARGET_COLUMN].to_numpy())
    train_shuffled = train_raw.with_columns(pl.Series(TARGET_COLUMN, shuffled_y, dtype=pl.Int8))

    x_tr, y_tr, lookups = build_train_features(train_shuffled)
    x_te, y_te = build_features(test_raw, lookups)
    assert y_te is not None

    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True)
    x_tr.with_columns(y_tr.alias(TARGET_COLUMN)).write_parquet(proc_dir / "features_train.parquet")
    x_te.with_columns(y_te.alias(TARGET_COLUMN)).write_parquet(proc_dir / "features_test.parquet")

    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    save_lookups(lookups, art_dir / "lookups.json")

    res = train(
        TrainConfig(
            config_name="sample",
            processed_dir=proc_dir,
            artifacts_dir=art_dir,
            figures_dir=tmp_path / "figures",
            model_card_path=tmp_path / "MODEL_CARD.md",
            split_config=SAMPLE_SPLIT_CONFIG,
            sample_boost_rounds=30,
            random_seed=42,
        )
    )
    auc: float = res.metrics["test"]["lightgbm_raw"]["roc_auc"]
    assert 0.47 <= auc <= 0.53, f"Expected ~0.50 AUC on shuffled labels, got {auc:.4f}"


def test_ablate_never_reads_test_split_and_train_uses_chosen_config(tmp_path: Path) -> None:
    """Verify ablate.py never reads features_test.parquet and default train reads chosen_config."""
    import json
    from unittest.mock import patch

    from flightdelay.train.ablate import AblationConfig, run_ablation

    train_raw, test_raw = _make_synthetic_dataset(n_train=240, n_test=80, seed=55)
    val_raw = test_raw.with_columns(
        pl.Series("FlightDate", [date(2023, 2, 28)] * test_raw.height, dtype=pl.Date)
    )

    x_tr, y_tr, lookups = build_train_features(train_raw)
    x_va, y_va = build_features(val_raw, lookups)
    x_te, y_te = build_features(test_raw, lookups)
    assert y_va is not None and y_te is not None

    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True)
    x_tr.with_columns(y_tr.alias(TARGET_COLUMN)).write_parquet(proc_dir / "features_train.parquet")
    x_va.with_columns(y_va.alias(TARGET_COLUMN)).write_parquet(proc_dir / "features_val.parquet")
    x_te.with_columns(y_te.alias(TARGET_COLUMN)).write_parquet(proc_dir / "features_test.parquet")

    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    save_lookups(lookups, art_dir / "lookups.json")

    orig_read_parquet = pl.read_parquet
    read_paths: list[Path] = []

    def _spy_read_parquet(source: Path, *args: object, **kwargs: object) -> pl.DataFrame:
        read_paths.append(Path(source))
        return orig_read_parquet(source, *args, **kwargs)

    with patch("flightdelay.train.ablate.pl.read_parquet", side_effect=_spy_read_parquet):
        ab_res = run_ablation(
            AblationConfig(
                config_name="default",
                processed_dir=proc_dir,
                artifacts_dir=art_dir,
                ablations_doc_path=tmp_path / "ABLATIONS.md",
                n_trials=2,
                num_boost_round=15,
                early_stopping_rounds=5,
                random_seed=42,
            )
        )

    assert all(p.name != "features_test.parquet" for p in read_paths)
    assert ab_res.chosen_config_path.exists()
    assert ab_res.ablations_doc_path.exists()

    # Verify build_features parity with chosen subset
    x_sub, _ = build_features(val_raw, lookups, feature_columns=ab_res.chosen_features)
    assert tuple(x_sub.columns) == ab_res.chosen_features

    # Verify default train() reads chosen_config.json and writes policy line to MODEL_CARD.md
    tr_res = train(
        TrainConfig(
            config_name="default",
            processed_dir=proc_dir,
            artifacts_dir=art_dir,
            figures_dir=tmp_path / "figures",
            model_card_path=tmp_path / "MODEL_CARD.md",
            split_config=SAMPLE_SPLIT_CONFIG,
            num_boost_round=15,
            early_stopping_rounds=5,
            random_seed=42,
        )
    )
    train_cfg_json = json.loads(tr_res.train_config_path.read_text(encoding="utf-8"))
    assert train_cfg_json["chosen_config_source"] == str(ab_res.chosen_config_path)
    assert tuple(train_cfg_json["feature_columns"]) == ab_res.chosen_features
    mc_text = tr_res.model_card_path.read_text(encoding="utf-8")
    assert "Test set was evaluated once, after model selection on validation." in mc_text


def test_train_ignores_mismatched_chosen_config(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify train --config X ignores and warns on chosen_config.json with config_name != X."""
    import json
    import logging

    train_raw, test_raw = _make_synthetic_dataset(n_train=120, n_test=40, seed=7)
    x_tr, y_tr, lookups = build_train_features(train_raw)
    x_te, y_te = build_features(test_raw, lookups)
    assert y_te is not None

    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True)
    x_tr.with_columns(y_tr.alias(TARGET_COLUMN)).write_parquet(proc_dir / "features_train.parquet")
    x_te.with_columns(y_te.alias(TARGET_COLUMN)).write_parquet(proc_dir / "features_test.parquet")

    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    save_lookups(lookups, art_dir / "lookups.json")
    (art_dir / "chosen_config.json").write_text(
        json.dumps(
            {
                "config_name": "sample",
                "feature_columns": ["month", "distance"],
                "lgb_params": {"num_leaves": 15},
            }
        ),
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING):
        res = train(
            TrainConfig(
                config_name="default",
                processed_dir=proc_dir,
                artifacts_dir=art_dir,
                figures_dir=tmp_path / "figures",
                model_card_path=tmp_path / "MODEL_CARD.md",
                split_config=SAMPLE_SPLIT_CONFIG,
                sample_boost_rounds=10,
                random_seed=42,
            )
        )

    assert "Ignoring" in caplog.text
    train_cfg = json.loads(res.train_config_path.read_text(encoding="utf-8"))
    assert train_cfg["chosen_config_source"] is None
    assert tuple(train_cfg["feature_columns"]) == FEATURE_COLUMNS


def test_ablate_train_sample_subsamples_train_and_scores_full_val(tmp_path: Path) -> None:
    """Verify --train-sample N subsamples train, scores full val, and documents the size."""
    import json

    from flightdelay.train.ablate import AblationConfig, build_parser, run_ablation

    parser = build_parser()
    parsed = parser.parse_args(["--config", "default", "--train-sample", "100"])
    assert parsed.train_sample == 100

    train_raw, test_raw = _make_synthetic_dataset(n_train=200, n_test=90, seed=17)
    val_raw = test_raw.with_columns(
        pl.Series("FlightDate", [date(2023, 2, 28)] * test_raw.height, dtype=pl.Date)
    )

    x_tr, y_tr, lookups = build_train_features(train_raw)
    x_va, y_va = build_features(val_raw, lookups)
    x_te, y_te = build_features(test_raw, lookups)
    assert y_va is not None and y_te is not None

    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True)
    x_tr.with_columns(y_tr.alias(TARGET_COLUMN)).write_parquet(proc_dir / "features_train.parquet")
    x_va.with_columns(y_va.alias(TARGET_COLUMN)).write_parquet(proc_dir / "features_val.parquet")
    x_te.with_columns(y_te.alias(TARGET_COLUMN)).write_parquet(proc_dir / "features_test.parquet")

    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    save_lookups(lookups, art_dir / "lookups.json")

    res = run_ablation(
        AblationConfig(
            config_name="default",
            processed_dir=proc_dir,
            artifacts_dir=art_dir,
            ablations_doc_path=tmp_path / "ABLATIONS.md",
            train_sample=100,
            n_trials=2,
            num_boost_round=10,
            early_stopping_rounds=5,
            random_seed=42,
        )
    )

    chosen = json.loads(res.chosen_config_path.read_text(encoding="utf-8"))
    assert chosen["train_rows_used"] == 100
    assert chosen["train_rows_total"] == 200
    doc_text = res.ablations_doc_path.read_text(encoding="utf-8")
    assert "100 / 200 rows" in doc_text
    assert "full validation split: 90 rows" in doc_text


def test_ablate_selection_rule_parsimony_and_ece_tiebreak() -> None:
    """Verify select_best_variant picks fewest features within 0.001 AUC, tie-breaking by ECE."""
    from flightdelay.train.ablate import select_best_variant

    rows = [
        {"variant": "a_all_18", "n_features": 18, "roc_auc": 0.7000, "ece": 0.010},
        {"variant": "c_drop_raw_airports", "n_features": 16, "roc_auc": 0.6992, "ece": 0.015},
        {
            "variant": "f_drop_dom_and_raw_airports",
            "n_features": 15,
            "roc_auc": 0.6994,
            "ece": 0.012,
        },
        {"variant": "e_rate_and_calendar_only", "n_features": 11, "roc_auc": 0.6900, "ece": 0.010},
        {"variant": "g_logistic_regression", "n_features": 18, "roc_auc": 0.7500, "ece": 0.010},
    ]
    chosen = select_best_variant(rows, auc_tol=0.001)
    assert chosen["variant"] == "f_drop_dom_and_raw_airports"

    # Tie on n_features=15 -> lower ECE wins
    rows_tie = [
        {"variant": "v1", "n_features": 15, "roc_auc": 0.7000, "ece": 0.025},
        {"variant": "v2", "n_features": 15, "roc_auc": 0.6995, "ece": 0.012},
    ]
    assert select_best_variant(rows_tie, auc_tol=0.001)["variant"] == "v2"


def test_lomo_calibration_decision_and_model_card_sections(tmp_path: Path) -> None:
    """Verify LOMO calibration decision logic and new MODEL_CARD.md sections."""
    from flightdelay.train.trainer import decide_calibration_lomo

    # Synthetic 2-month val where raw probs are systematically shifted by +0.3 (cal helps)
    rng = np.random.default_rng(12)
    n = 200
    months = np.array([7] * 100 + [8] * 100, dtype=np.int8)
    true_p = rng.uniform(0.1, 0.5, size=n)
    y_val = (rng.random(n) < true_p).astype(np.int8)
    raw_bad = np.clip(true_p + 0.35, 0.01, 0.99)
    df_val = pl.DataFrame({"month": months})

    cal_good, _, dec_good = decide_calibration_lomo(df_val, y_val, raw_bad)
    assert cal_good["method"] == "isotonic"
    assert dec_good["chosen_method"] == "isotonic"

    # Perfectly calibrated raw probs -> LOMO isotonic should not improve both ECE and Brier
    cal_id, _, dec_id = decide_calibration_lomo(df_val, y_val, true_p)
    assert cal_id["method"] == "identity"
    assert dec_id["chosen_method"] == "identity"

    # Verify MODEL_CARD.md contains all required sections from metrics.json
    train_raw, test_raw = _make_synthetic_dataset(n_train=120, n_test=60, seed=21)
    x_tr, y_tr, lookups = build_train_features(train_raw)
    x_te, y_te = build_features(test_raw, lookups)
    assert y_te is not None

    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True)
    x_tr.with_columns(y_tr.alias(TARGET_COLUMN)).write_parquet(proc_dir / "features_train.parquet")
    x_te.with_columns(y_te.alias(TARGET_COLUMN)).write_parquet(proc_dir / "features_test.parquet")

    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    save_lookups(lookups, art_dir / "lookups.json")

    res = train(
        TrainConfig(
            config_name="sample",
            processed_dir=proc_dir,
            artifacts_dir=art_dir,
            figures_dir=tmp_path / "figures",
            model_card_path=tmp_path / "MODEL_CARD.md",
            split_config=SAMPLE_SPLIT_CONFIG,
            sample_boost_rounds=10,
            random_seed=42,
        )
    )
    mc = res.model_card_path.read_text(encoding="utf-8")
    assert "## 6. Per-Test-Month Breakdown" in mc
    assert "## 7. Seasonal Drift" in mc
    assert "## 8. Results vs SRS Targets" in mc
    assert "## 12. Process Note" in mc
