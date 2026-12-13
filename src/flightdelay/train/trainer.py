"""Chronological LightGBM training, baseline comparison, calibration, and model card."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import pandas as pd
import polars as pl

from flightdelay.constants import TARGET_COLUMN
from flightdelay.evaluate.metrics import (
    compute_metrics,
    plot_calibration_curve,
    plot_feature_importance,
    plot_pr_curve,
    plot_roc_curve,
    slice_metrics,
)
from flightdelay.features.build import FEATURE_COLUMNS
from flightdelay.features.lookups import load_lookups
from flightdelay.features.splits import DEFAULT_SPLIT_CONFIG, SAMPLE_SPLIT_CONFIG, SplitConfig

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
DEFAULT_PROCESSED_DIR: Path = REPO_ROOT / "data/processed"
DEFAULT_ARTIFACTS_DIR: Path = REPO_ROOT / "artifacts"
DEFAULT_FIGURES_DIR: Path = REPO_ROOT / "docs/figures"
DEFAULT_MODEL_CARD_PATH: Path = REPO_ROOT / "docs/MODEL_CARD.md"

CATEGORICAL_COLUMNS: tuple[str, ...] = ("airline", "origin", "dest")
NUMERIC_COLUMNS: tuple[str, ...] = tuple(
    col for col in FEATURE_COLUMNS if col not in CATEGORICAL_COLUMNS
)

DEFAULT_LGB_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 10.0,
    "cat_smooth": 50.0,
    "min_data_per_group": 200,
    "max_cat_threshold": 32,
    "n_jobs": -1,
    "verbose": -1,
}


@dataclass(frozen=True)
class TrainConfig:
    """Configuration for chronological training, calibration, and artifact export."""

    config_name: str = "default"
    processed_dir: Path = DEFAULT_PROCESSED_DIR
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
    figures_dir: Path = DEFAULT_FIGURES_DIR
    model_card_path: Path = DEFAULT_MODEL_CARD_PATH
    split_config: SplitConfig = DEFAULT_SPLIT_CONFIG
    feature_columns: tuple[str, ...] | None = None
    lgb_params: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_LGB_PARAMS))
    num_boost_round: int = 1000
    sample_boost_rounds: int = 200
    early_stopping_rounds: int = 100
    random_seed: int = 42


@dataclass(frozen=True)
class TrainResult:
    """Summary of a completed training run and exported runtime artifacts."""

    model_path: Path
    calibrator_path: Path
    metrics_path: Path
    train_config_path: Path
    model_card_path: Path
    lookups_path: Path
    metrics: dict[str, Any]
    top_features: list[tuple[str, float]]
    figure_paths: list[Path]


def prepare_lgb_matrix(
    x_df: pl.DataFrame,
    lookups: dict[str, Any],
    feature_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Convert Polars feature DataFrame into a LightGBM-ready pandas DataFrame.

    Encodes active categorical columns (``airline``, ``origin``, ``dest``) as
    ``pandas.Categorical`` using the training vocabulary from ``lookups.json``
    so unseen categories at inference map to ``NaN`` (missing) cleanly.
    """
    active_cols: tuple[str, ...] = (
        tuple(feature_columns) if feature_columns is not None else FEATURE_COLUMNS
    )
    pdf: pd.DataFrame = x_df.select(list(active_cols)).to_pandas()
    airlines: list[str] = list(lookups.get("airlines", []))
    airports: list[str] = list(lookups.get("airports", []))

    if "airline" in active_cols:
        pdf["airline"] = pd.Categorical(pdf["airline"], categories=airlines)
    if "origin" in active_cols:
        pdf["origin"] = pd.Categorical(pdf["origin"], categories=airports)
    if "dest" in active_cols:
        pdf["dest"] = pd.Categorical(pdf["dest"], categories=airports)
    return pdf


def apply_calibrator(
    probs: npt.NDArray[np.floating[Any]],
    calibrator: dict[str, Any],
) -> npt.NDArray[np.float64]:
    """Apply a JSON-serialized monotonic calibrator using ``numpy.interp``."""
    x_thresh: npt.NDArray[np.float64] = np.asarray(
        calibrator["x_thresholds"], dtype=np.float64
    )
    y_vals: npt.NDArray[np.float64] = np.asarray(calibrator["y_values"], dtype=np.float64)
    clipped: npt.NDArray[np.float64] = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    return np.clip(np.interp(clipped, x_thresh, y_vals), 0.0, 1.0)


def fit_isotonic_calibrator(
    y_val: npt.NDArray[np.int_ | np.bool_],
    val_probs: npt.NDArray[np.floating[Any]],
) -> dict[str, Any]:
    """Fit isotonic regression via Pool Adjacent Violators (PAVA) and export JSON."""
    x = np.asarray(val_probs, dtype=np.float64)
    y = np.asarray(y_val, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    x_sorted = x[order]
    y_sorted = y[order]

    # Pool Adjacent Violators Algorithm (PAVA)
    blocks: list[list[float]] = []  # [sum_y, weight, min_x, max_x]
    for xi, yi in zip(x_sorted.tolist(), y_sorted.tolist(), strict=True):
        blocks.append([yi, 1.0, xi, xi])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (
            blocks[-1][0] / blocks[-1][1]
        ):
            b2 = blocks.pop()
            b1 = blocks[-1]
            b1[0] += b2[0]
            b1[1] += b2[1]
            b1[3] = b2[3]

    x_thresholds: list[float] = []
    y_values: list[float] = []
    for sum_y, weight, min_x, max_x in blocks:
        val = float(np.clip(sum_y / weight, 0.0, 1.0))
        x_thresholds.append(float(min_x))
        y_values.append(val)
        if max_x > min_x:
            x_thresholds.append(float(max_x))
            y_values.append(val)

    return {
        "method": "isotonic",
        "x_thresholds": x_thresholds,
        "y_values": y_values,
    }


def _design_matrix(
    x_df: pl.DataFrame,
    numeric_cols: Sequence[str],
    airlines_vocab: list[str],
    means: npt.NDArray[np.float64] | None = None,
    stds: npt.NDArray[np.float64] | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Build standardized numeric + optional one-hot airline + intercept design matrix."""
    num_mat = x_df.select(list(numeric_cols)).to_numpy().astype(np.float64)
    if means is None or stds is None:
        means = np.mean(num_mat, axis=0)
        stds = np.where(np.std(num_mat, axis=0) > 1e-8, np.std(num_mat, axis=0), 1.0)
    num_scaled = (num_mat - means) / stds

    parts: list[npt.NDArray[np.float64]] = [np.ones((x_df.height, 1), dtype=np.float64), num_scaled]
    if airlines_vocab and "airline" in x_df.columns:
        airline_to_idx = {code: idx for idx, code in enumerate(airlines_vocab)}
        oh = np.zeros((x_df.height, len(airlines_vocab)), dtype=np.float64)
        for row_idx, code in enumerate(x_df["airline"].to_list()):
            col_idx = airline_to_idx.get(str(code))
            if col_idx is not None:
                oh[row_idx, col_idx] = 1.0
        parts.append(oh)

    return np.hstack(parts), means, stds


def train_logistic_baseline(
    x_train: pl.DataFrame,
    y_train: npt.NDArray[np.int8],
    x_eval: pl.DataFrame,
    seed: int = 42,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
) -> npt.NDArray[np.float64]:
    """Fit L2-regularized logistic regression via Newton-IRLS in pure NumPy."""
    del seed  # deterministic Newton-IRLS
    numeric_cols: list[str] = [c for c in feature_columns if c not in CATEGORICAL_COLUMNS]
    airlines_vocab: list[str] = (
        sorted(x_train["airline"].unique().to_list()) if "airline" in feature_columns else []
    )
    x_tr, means, stds = _design_matrix(x_train, numeric_cols, airlines_vocab)
    x_ev, _, _ = _design_matrix(x_eval, numeric_cols, airlines_vocab, means=means, stds=stds)

    y_f = y_train.astype(np.float64)
    n_features = x_tr.shape[1]
    w = np.zeros(n_features, dtype=np.float64)
    reg = 1e-2 * np.eye(n_features, dtype=np.float64)
    reg[0, 0] = 0.0  # do not regularize intercept

    for _ in range(12):
        logits = np.clip(x_tr @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        weights = np.maximum(p * (1.0 - p), 1e-6)
        grad = x_tr.T @ (p - y_f) + reg @ w
        hess = (x_tr.T * weights) @ x_tr + reg
        step = np.linalg.solve(hess, grad)
        w -= step
        if float(np.max(np.abs(step))) < 1e-6:
            break

    eval_logits = np.clip(x_ev @ w, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-eval_logits))


def decide_calibration_lomo(
    df_val: pl.DataFrame,
    y_val: npt.NDArray[np.int8],
    val_probs_raw: npt.NDArray[np.float64],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Decide whether to apply isotonic calibration via LOMO within the validation split.

    Fits isotonic on all other validation months and scores each held-out month.
    Accepts full-validation isotonic calibration only if it improves BOTH mean
    held-out ECE and mean held-out Brier versus raw probabilities.
    """
    identity_cal: dict[str, Any] = {
        "method": "identity",
        "x_thresholds": [0.0, 1.0],
        "y_values": [0.0, 1.0],
    }
    candidate_cal: dict[str, Any] = fit_isotonic_calibrator(y_val, val_probs_raw)

    months: npt.NDArray[np.int8] = df_val["month"].to_numpy().astype(np.int8)
    unique_months: list[int] = sorted(int(m) for m in np.unique(months))
    if len(unique_months) < 2:
        decision = {
            "chosen_method": "identity",
            "reason": "Skipped LOMO calibration check: fewer than 2 validation months.",
            "lomo": None,
        }
        return identity_cal, candidate_cal, decision

    raw_eces: list[float] = []
    raw_briers: list[float] = []
    cal_eces: list[float] = []
    cal_briers: list[float] = []

    for m in unique_months:
        eval_mask = months == m
        fit_mask = ~eval_mask
        iso_m = fit_isotonic_calibrator(y_val[fit_mask], val_probs_raw[fit_mask])
        cal_probs_m = apply_calibrator(val_probs_raw[eval_mask], iso_m)

        m_raw = compute_metrics(y_val[eval_mask], val_probs_raw[eval_mask])
        m_cal = compute_metrics(y_val[eval_mask], cal_probs_m)
        raw_eces.append(m_raw["ece"])
        raw_briers.append(m_raw["brier"])
        cal_eces.append(m_cal["ece"])
        cal_briers.append(m_cal["brier"])

    mean_raw_ece: float = float(np.mean(raw_eces))
    mean_raw_brier: float = float(np.mean(raw_briers))
    mean_cal_ece: float = float(np.mean(cal_eces))
    mean_cal_brier: float = float(np.mean(cal_briers))

    improved_both: bool = (mean_cal_ece < mean_raw_ece) and (mean_cal_brier < mean_raw_brier)
    lomo_summary: dict[str, float] = {
        "mean_raw_ece": mean_raw_ece,
        "mean_cal_ece": mean_cal_ece,
        "mean_raw_brier": mean_raw_brier,
        "mean_cal_brier": mean_cal_brier,
    }
    if improved_both:
        decision = {
            "chosen_method": "isotonic",
            "reason": (
                "Accepted: LOMO validation improved both mean ECE "
                f"({mean_raw_ece:.4f} -> {mean_cal_ece:.4f}) and mean Brier "
                f"({mean_raw_brier:.4f} -> {mean_cal_brier:.4f})."
            ),
            "lomo": lomo_summary,
        }
        return candidate_cal, candidate_cal, decision

    decision = {
        "chosen_method": "identity",
        "reason": (
            "Rejected: LOMO validation did not improve both mean ECE "
            f"({mean_raw_ece:.4f} -> {mean_cal_ece:.4f}) and mean Brier "
            f"({mean_raw_brier:.4f} -> {mean_cal_brier:.4f}); using identity calibrator."
        ),
        "lomo": lomo_summary,
    }
    return identity_cal, candidate_cal, decision


def _compute_test_by_month(
    df_test: pl.DataFrame,
    y_test: npt.NDArray[np.int8],
    test_probs: npt.NDArray[np.float64],
    test_year: int,
) -> list[dict[str, Any]]:
    """Compute per-month rows, late rate, ROC-AUC, and ECE on the test set."""
    months: npt.NDArray[np.int8] = df_test["month"].to_numpy().astype(np.int8)
    rows: list[dict[str, Any]] = []
    for m in sorted(int(v) for v in np.unique(months)):
        mask = months == m
        y_m = y_test[mask]
        p_m = test_probs[mask]
        met = compute_metrics(y_m, p_m)
        rows.append(
            {
                "month": f"{test_year:04d}-{m:02d}",
                "rows": int(np.sum(mask)),
                "late_rate": float(np.mean(y_m)),
                "roc_auc": met["roc_auc"],
                "ece": met["ece"],
            }
        )
    return rows


def _evaluate_srs_targets(primary_metrics: dict[str, float]) -> list[dict[str, Any]]:
    """Evaluate primary test LightGBM metrics against docs/SRS.md targets."""
    return [
        {
            "metric": "ROC-AUC",
            "target": ">= 0.65 (stretch 0.70)",
            "actual": primary_metrics["roc_auc"],
            "passed": bool(primary_metrics["roc_auc"] >= 0.65),
        },
        {
            "metric": "Calibration ECE",
            "target": "< 0.03",
            "actual": primary_metrics["ece"],
            "passed": bool(primary_metrics["ece"] < 0.03),
        },
        {
            "metric": "Brier Skill Score",
            "target": "> 0",
            "actual": primary_metrics["brier_skill_score"],
            "passed": bool(primary_metrics["brier_skill_score"] > 0.0),
        },
        {
            "metric": "Top-Decile Lift",
            "target": "> 1.5x",
            "actual": primary_metrics["top_decile_lift"],
            "passed": bool(primary_metrics["top_decile_lift"] > 1.5),
        },
    ]


def _render_model_card(
    config: TrainConfig,
    active_features: tuple[str, ...],
    chosen_config_source: str | None,
    row_counts: dict[str, int],
    metrics_payload: dict[str, Any],
    top_features: list[tuple[str, float]],
    slices: dict[str, list[dict[str, object]]],
) -> str:
    """Render Markdown content for ``docs/MODEL_CARD.md`` from ``metrics_payload``."""
    test_metrics: dict[str, dict[str, float]] = metrics_payload["test"]
    split_cfg: SplitConfig = config.split_config
    val_range: str = (
        f"{split_cfg.val_start} to {split_cfg.val_end}"
        if split_cfg.val_start is not None
        else "None (sample config)"
    )

    lines: list[str] = [
        "# Model Card — Flight Delay Predictor",
        "",
        "## 1. Overview & Intended Use",
        "- **Task**: Predict $\\mathbb{P}(\\text{ArrDelay} \\ge 15\\text{ min})$ from "
        "pre-departure schedule and historical lookup features.",
        "- **Intended Use**: Pre-departure flight delay risk estimation for US domestic "
        "commercial flights; educational/portfolio ML system.",
        f"- **Config**: `{config.config_name}` | **Seed**: `{config.random_seed}`",
        f"- **Chosen Config**: `{chosen_config_source or 'default built-in'}`",
        "- **Evaluation Policy**: Test set was evaluated once, after model selection "
        "on validation.",
        "",
        "## 2. Data Period, Size & Chronological Splits",
        f"- **Train**: {split_cfg.train_start} to {split_cfg.train_end} "
        f"({row_counts['train']:,} rows)",
        f"- **Validation**: {val_range} ({row_counts.get('val', 0):,} rows)",
        f"- **Test (Holdout)**: {split_cfg.test_start} to {split_cfg.test_end} "
        f"({row_counts['test']:,} rows)",
        "",
        "## 3. Feature List",
        ", ".join(f"`{c}`" for c in active_features),
        "",
        "## 4. Test Set Metrics (Baselines vs LightGBM)",
        "",
        "| Model | ROC-AUC | PR-AUC | Brier | Log Loss | ECE | Brier Skill | Top-10% Lift |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model_name, m in test_metrics.items():
        lines.append(
            f"| {model_name} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | "
            f"{m['brier']:.4f} | {m['log_loss']:.4f} | {m['ece']:.4f} | "
            f"{m['brier_skill_score']:.4f} | {m['top_decile_lift']:.2f}x |"
        )

    cal_decision: dict[str, Any] = metrics_payload.get("calibration_decision", {})
    lines.extend(
        [
            "",
            "## 5. Calibration Summary",
            f"- **Chosen Method**: `{cal_decision.get('chosen_method', 'identity')}`",
            f"- **Decision**: {cal_decision.get('reason', 'N/A')}",
        ]
    )
    if "lightgbm_raw" in test_metrics and "lightgbm_calibrated" in test_metrics:
        raw_m = test_metrics["lightgbm_raw"]
        cal_m = test_metrics["lightgbm_calibrated"]
        lines.append(
            f"- **Test Raw**: Brier={raw_m['brier']:.4f}, ECE={raw_m['ece']:.4f}"
        )
        lines.append(
            f"- **Test Isotonic Candidate**: Brier={cal_m['brier']:.4f}, ECE={cal_m['ece']:.4f}"
        )

    lines.extend(["", "## 6. Per-Test-Month Breakdown", ""])
    lines.extend(
        [
            "| Month | Rows | Late Rate | ROC-AUC | ECE |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in metrics_payload.get("test_by_month", []):
        lines.append(
            f"| `{row['month']}` | {int(row['rows']):,} | {float(row['late_rate']) * 100:.2f}% "
            f"| {float(row['roc_auc']):.4f} | {float(row['ece']):.4f} |"
        )

    drift: dict[str, float | None] = metrics_payload.get("split_late_rates", {})
    val_rate_str: str = (
        f"{float(drift['val']) * 100:.2f}%" if drift.get("val") is not None else "N/A"
    )
    lines.extend(
        [
            "",
            "## 7. Seasonal Drift",
            f"- **Train Late Rate**: {float(drift.get('train', 0.0)) * 100:.2f}%",
            f"- **Validation Late Rate**: {val_rate_str}",
            f"- **Test Late Rate**: {float(drift.get('test', 0.0)) * 100:.2f}%",
            "",
            "## 8. Results vs SRS Targets",
            "",
            "| Metric | Target | Actual | Status |",
            "| --- | --- | ---: | --- |",
        ]
    )
    for item in metrics_payload.get("srs_targets", []):
        status_str: str = "PASS" if item["passed"] else "FAIL"
        lines.append(
            f"| {item['metric']} | {item['target']} | {float(item['actual']):.4f} | "
            f"{status_str} |"
        )

    lines.extend(["", "## 9. Top Features by Gain", ""])
    for fname, gain in top_features[:10]:
        lines.append(f"- `{fname}`: {gain:,.1f}")

    lines.extend(["", "## 10. Subgroup Slice Results (Test Set, >= 1,000 rows)"])
    for dim_name, dim_rows in slices.items():
        lines.extend(
            [
                "",
                f"### By `{dim_name}`",
                "",
                "| Slice | Rows | Late Rate | ROC-AUC |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for r in dim_rows:
            late_pct: float = float(r["late_rate"]) * 100.0  # type: ignore[arg-type]
            auc_val: float = float(r["roc_auc"])  # type: ignore[arg-type]
            lines.append(
                f"| `{r['slice']}` | {int(r['rows']):,} | {late_pct:.2f}% | {auc_val:.4f} |"  # type: ignore[arg-type]
            )

    lines.extend(
        [
            "",
            "## 11. Limitations",
            "- **No live weather**: Uses monthly/historical airport baselines rather than "
            "METAR/TAF forecasts.",
            "- **No prior-flight / tail-number propagation**: Does not track inbound aircraft "
            "delays at inference time.",
            "- **Schedule-only**: Uses pre-departure scheduled fields and static training lookups.",
            "- **Scope**: US domestic commercial flights from 2023–2024 BTS On-Time data only.",
            "",
            "## 12. Process Note",
            "- The feature-ablation and hyperparameter selection rule is fixed in code "
            "(`src/flightdelay/train/ablate.py`), and the end-to-end pipeline was run "
            "more than once during development and verification.",
            "",
        ]
    )
    return "\n".join(lines)


def train(config: TrainConfig) -> TrainResult:
    """Train baselines and LightGBM, calibrate on val (if present), and export artifacts."""
    train_pq: Path = config.processed_dir / "features_train.parquet"
    val_pq: Path = config.processed_dir / "features_val.parquet"
    test_pq: Path = config.processed_dir / "features_test.parquet"
    lookups_path: Path = config.artifacts_dir / "lookups.json"
    chosen_path: Path = config.artifacts_dir / "chosen_config.json"

    for required in (train_pq, test_pq, lookups_path):
        if not required.exists():
            raise FileNotFoundError(f"Required training input missing: {required}")

    active_features: tuple[str, ...] = (
        config.feature_columns if config.feature_columns is not None else FEATURE_COLUMNS
    )
    lgb_params: dict[str, Any] = dict(config.lgb_params)
    chosen_config_source: str | None = None

    if chosen_path.exists():
        chosen_payload: dict[str, Any] = json.loads(chosen_path.read_text(encoding="utf-8"))
        if chosen_payload.get("config_name") != config.config_name:
            logging.getLogger(__name__).warning(
                "Ignoring %s: config_name=%r does not match %r.",
                chosen_path,
                chosen_payload.get("config_name"),
                config.config_name,
            )
        else:
            if config.feature_columns is None and "feature_columns" in chosen_payload:
                active_features = tuple(chosen_payload["feature_columns"])
            if "lgb_params" in chosen_payload:
                lgb_params.update(chosen_payload["lgb_params"])
            chosen_config_source = str(chosen_path)

    active_cats: list[str] = [c for c in CATEGORICAL_COLUMNS if c in active_features]

    lookups: dict[str, Any] = load_lookups(lookups_path)
    df_train: pl.DataFrame = pl.read_parquet(train_pq)
    df_test: pl.DataFrame = pl.read_parquet(test_pq)
    df_val: pl.DataFrame | None = pl.read_parquet(val_pq) if val_pq.exists() else None

    x_train_pl: pl.DataFrame = df_train.select(list(active_features))
    y_train: npt.NDArray[np.int8] = df_train[TARGET_COLUMN].to_numpy().astype(np.int8)
    x_test_pl: pl.DataFrame = df_test.select(list(active_features))
    y_test: npt.NDArray[np.int8] = df_test[TARGET_COLUMN].to_numpy().astype(np.int8)

    x_train_pd: pd.DataFrame = prepare_lgb_matrix(x_train_pl, lookups, active_features)
    x_test_pd: pd.DataFrame = prepare_lgb_matrix(x_test_pl, lookups, active_features)

    train_base_rate: float = float(np.mean(y_train))

    # Baselines on test set
    prob_const: npt.NDArray[np.float64] = np.full(len(y_test), train_base_rate, dtype=np.float64)
    prob_route: npt.NDArray[np.float64] = (
        df_test["route_late_rate"].to_numpy().astype(np.float64)
    )
    prob_logreg: npt.NDArray[np.float64] = train_logistic_baseline(
        x_train_pl,
        y_train,
        x_test_pl,
        seed=config.random_seed,
        feature_columns=active_features,
    )

    # LightGBM binary classifier (no scale_pos_weight / class re-weighting)
    lgb_params.update(
        {
            "seed": config.random_seed,
            "bagging_seed": config.random_seed,
            "feature_fraction_seed": config.random_seed,
        }
    )
    dtrain = lgb.Dataset(
        x_train_pd,
        label=y_train,
        categorical_feature=active_cats,
        free_raw_data=False,
    )

    has_val: bool = df_val is not None and config.config_name == "default"
    if has_val and df_val is not None:
        x_val_pl: pl.DataFrame = df_val.select(list(active_features))
        y_val: npt.NDArray[np.int8] = df_val[TARGET_COLUMN].to_numpy().astype(np.int8)
        x_val_pd: pd.DataFrame = prepare_lgb_matrix(x_val_pl, lookups, active_features)
        dval = lgb.Dataset(
            x_val_pd,
            label=y_val,
            categorical_feature=active_cats,
            reference=dtrain,
            free_raw_data=False,
        )
        booster: lgb.Booster = lgb.train(
            lgb_params,
            dtrain,
            num_boost_round=config.num_boost_round,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(config.early_stopping_rounds, verbose=False)],
        )
        val_probs_raw: npt.NDArray[np.float64] = np.asarray(
            booster.predict(x_val_pd), dtype=np.float64
        )
        calibrator, candidate_cal, cal_decision = decide_calibration_lomo(
            df_val, y_val, val_probs_raw
        )
    else:
        print("Skipping isotonic calibration: sample config has no validation split.")
        booster = lgb.train(
            lgb_params,
            dtrain,
            num_boost_round=config.sample_boost_rounds,
        )
        calibrator = {
            "method": "identity",
            "x_thresholds": [0.0, 1.0],
            "y_values": [0.0, 1.0],
        }
        candidate_cal = calibrator
        cal_decision = {
            "chosen_method": "identity",
            "reason": "Calibration skipped: sample config has no validation split.",
            "lomo": None,
        }

    # Save LightGBM text model and verify pred_contrib on loaded model
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    model_path: Path = config.artifacts_dir / "model.lgb"
    booster.save_model(str(model_path))

    loaded_booster = lgb.Booster(model_file=str(model_path))
    test_probs_raw: npt.NDArray[np.float64] = np.asarray(
        loaded_booster.predict(x_test_pd), dtype=np.float64
    )
    test_probs_candidate_cal: npt.NDArray[np.float64] = apply_calibrator(
        test_probs_raw, candidate_cal
    )
    test_probs_primary: npt.NDArray[np.float64] = (
        test_probs_candidate_cal if calibrator["method"] == "isotonic" else test_probs_raw
    )

    sample_slice: pd.DataFrame = x_test_pd.iloc[: min(64, len(x_test_pd))]
    contribs: npt.NDArray[np.float64] = np.asarray(
        loaded_booster.predict(sample_slice, pred_contrib=True), dtype=np.float64
    )
    raw_margin: npt.NDArray[np.float64] = np.asarray(
        loaded_booster.predict(sample_slice, raw_score=True), dtype=np.float64
    )
    if not np.allclose(contribs.sum(axis=1), raw_margin, atol=1e-5):
        raise RuntimeError("pred_contrib values do not sum to LightGBM raw margin.")

    # Metrics
    test_metrics: dict[str, dict[str, float]] = {
        "baseline_constant": compute_metrics(y_test, prob_const, base_rate=train_base_rate),
        "baseline_route_rate": compute_metrics(y_test, prob_route, base_rate=train_base_rate),
        "baseline_logreg": compute_metrics(y_test, prob_logreg, base_rate=train_base_rate),
        "lightgbm_raw": compute_metrics(y_test, test_probs_raw, base_rate=train_base_rate),
    }
    if has_val:
        test_metrics["lightgbm_calibrated"] = compute_metrics(
            y_test, test_probs_candidate_cal, base_rate=train_base_rate
        )

    primary_key: str = (
        "lightgbm_calibrated"
        if (calibrator["method"] == "isotonic" and "lightgbm_calibrated" in test_metrics)
        else "lightgbm_raw"
    )
    metrics_payload: dict[str, Any] = {
        "test": test_metrics,
        "calibration_decision": cal_decision,
        "split_late_rates": {
            "train": train_base_rate,
            "val": float(np.mean(y_val)) if has_val else None,
            "test": float(np.mean(y_test)),
        },
        "test_by_month": _compute_test_by_month(
            df_test, y_test, test_probs_primary, config.split_config.test_start.year
        ),
        "srs_targets": _evaluate_srs_targets(test_metrics[primary_key]),
    }
    if has_val and df_val is not None:
        val_probs_cal = apply_calibrator(val_probs_raw, candidate_cal)
        metrics_payload["val"] = {
            "lightgbm_raw": compute_metrics(y_val, val_probs_raw, base_rate=train_base_rate),
            "lightgbm_calibrated": compute_metrics(
                y_val, val_probs_cal, base_rate=train_base_rate
            ),
        }

    calibrator_path: Path = config.artifacts_dir / "calibrator.json"
    calibrator_path.write_text(json.dumps(calibrator, indent=2), encoding="utf-8")

    metrics_path: Path = config.artifacts_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    row_counts: dict[str, int] = {"train": df_train.height, "test": df_test.height}
    if has_val and df_val is not None:
        row_counts["val"] = df_val.height

    train_config_payload: dict[str, Any] = {
        "config_name": config.config_name,
        "chosen_config_source": chosen_config_source,
        "random_seed": config.random_seed,
        "lgb_params": lgb_params,
        "split_dates": {
            "train_start": config.split_config.train_start.isoformat(),
            "train_end": config.split_config.train_end.isoformat(),
            "val_start": (
                config.split_config.val_start.isoformat()
                if config.split_config.val_start
                else None
            ),
            "val_end": (
                config.split_config.val_end.isoformat() if config.split_config.val_end else None
            ),
            "test_start": config.split_config.test_start.isoformat(),
            "test_end": config.split_config.test_end.isoformat(),
        },
        "feature_columns": list(active_features),
        "lightgbm_version": lgb.__version__,
        "trained_at_utc": datetime.now(tz=UTC).isoformat(),
        "row_counts": row_counts,
        "best_iteration": loaded_booster.current_iteration(),
    }
    train_config_path: Path = config.artifacts_dir / "train_config.json"
    train_config_path.write_text(json.dumps(train_config_payload, indent=2), encoding="utf-8")

    # Feature importance & plots
    gains: npt.NDArray[np.float64] = np.asarray(
        loaded_booster.feature_importance(importance_type="gain"), dtype=np.float64
    )
    top_features: list[tuple[str, float]] = sorted(
        zip(active_features, gains.tolist(), strict=True),
        key=lambda item: item[1],
        reverse=True,
    )

    figure_paths: list[Path] = [
        plot_calibration_curve(
            y_test,
            test_probs_raw,
            test_probs_candidate_cal if has_val else None,
            config.figures_dir / "calibration_curve.png",
        ),
        plot_roc_curve(
            y_test,
            {
                "Route Rate": prob_route,
                "Logistic Reg": prob_logreg,
                "LightGBM": test_probs_primary,
            },
            config.figures_dir / "roc_curve.png",
        ),
        plot_pr_curve(
            y_test,
            {
                "Route Rate": prob_route,
                "Logistic Reg": prob_logreg,
                "LightGBM": test_probs_primary,
            },
            config.figures_dir / "pr_curve.png",
        ),
        plot_feature_importance(
            active_features,
            gains,
            config.figures_dir / "feature_importance.png",
        ),
    ]

    slices: dict[str, list[dict[str, object]]] = {
        dim: slice_metrics(df_test, y_test, test_probs_primary, by=dim, min_rows=1000)
        for dim in ("airline", "dep_hour_bucket", "month")
    }
    model_card_md: str = _render_model_card(
        config=config,
        active_features=active_features,
        chosen_config_source=chosen_config_source,
        row_counts=row_counts,
        metrics_payload=metrics_payload,
        top_features=top_features,
        slices=slices,
    )
    config.model_card_path.parent.mkdir(parents=True, exist_ok=True)
    config.model_card_path.write_text(model_card_md, encoding="utf-8")

    return TrainResult(
        model_path=model_path,
        calibrator_path=calibrator_path,
        metrics_path=metrics_path,
        train_config_path=train_config_path,
        model_card_path=config.model_card_path,
        lookups_path=lookups_path,
        metrics=metrics_payload,
        top_features=top_features,
        figure_paths=figure_paths,
    )


def default_config_for_name(name: str) -> TrainConfig:
    """Build a ``TrainConfig`` for ``"sample"`` or ``"default"``."""
    split_cfg: SplitConfig = SAMPLE_SPLIT_CONFIG if name == "sample" else DEFAULT_SPLIT_CONFIG
    return TrainConfig(config_name=name, split_config=split_cfg)
