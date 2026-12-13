"""Feature ablation and hyperparameter search on the validation split only.

This module MUST NEVER read ``features_test.parquet``. All model selection
decisions are made strictly on the validation split.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import polars as pl

from flightdelay.constants import TARGET_COLUMN
from flightdelay.evaluate.metrics import compute_metrics
from flightdelay.features.build import FEATURE_COLUMNS
from flightdelay.features.lookups import load_lookups
from flightdelay.train.trainer import (
    CATEGORICAL_COLUMNS,
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_LGB_PARAMS,
    DEFAULT_PROCESSED_DIR,
    REPO_ROOT,
    prepare_lgb_matrix,
    train_logistic_baseline,
)

DEFAULT_ABLATIONS_DOC_PATH: Path = REPO_ROOT / "docs/ABLATIONS.md"

CALENDAR_FEATURES: tuple[str, ...] = (
    "month",
    "day_of_week",
    "day_of_month",
    "is_weekend",
    "days_to_nearest_holiday",
)
RATE_FEATURES: tuple[str, ...] = (
    "airline_late_rate",
    "origin_late_rate",
    "dest_late_rate",
    "route_late_rate",
    "origin_hour_late_rate",
    "origin_hour_volume",
)


def build_ablation_variants() -> dict[str, tuple[str, ...]]:
    """Return the ordered dictionary of feature ablation variants (a..f)."""
    return {
        "a_all_18": FEATURE_COLUMNS,
        "b_drop_day_of_month": tuple(c for c in FEATURE_COLUMNS if c != "day_of_month"),
        "c_drop_raw_airports": tuple(c for c in FEATURE_COLUMNS if c not in {"origin", "dest"}),
        "d_drop_raw_cats": tuple(
            c for c in FEATURE_COLUMNS if c not in {"airline", "origin", "dest"}
        ),
        "e_rate_and_calendar_only": tuple(
            c for c in FEATURE_COLUMNS if c in CALENDAR_FEATURES or c in RATE_FEATURES
        ),
        "f_drop_dom_and_raw_airports": tuple(
            c for c in FEATURE_COLUMNS if c not in {"day_of_month", "origin", "dest"}
        ),
    }


@dataclass(frozen=True)
class AblationConfig:
    """Configuration for validation-only ablation and random search."""

    config_name: str = "default"
    processed_dir: Path = DEFAULT_PROCESSED_DIR
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
    ablations_doc_path: Path = DEFAULT_ABLATIONS_DOC_PATH
    train_sample: int = 2_000_000
    n_trials: int = 20
    num_boost_round: int = 500
    early_stopping_rounds: int = 100
    random_seed: int = 42


@dataclass(frozen=True)
class AblationResult:
    """Summary of validation-only ablation and hyperparameter search."""

    variant_rows: list[dict[str, Any]]
    trial_rows: list[dict[str, Any]]
    best_variant: str
    chosen_features: tuple[str, ...]
    chosen_params: dict[str, Any]
    chosen_config_path: Path
    ablations_doc_path: Path


def _eval_lgb_variant(
    df_train: pl.DataFrame,
    y_train: npt.NDArray[np.int8],
    df_val: pl.DataFrame,
    y_val: npt.NDArray[np.int8],
    lookups: dict[str, Any],
    feature_cols: tuple[str, ...],
    lgb_params: dict[str, Any],
    num_boost_round: int,
    early_stopping_rounds: int,
    seed: int,
) -> dict[str, float]:
    """Train one LightGBM variant on train and score on val only."""
    active_cats: list[str] = [c for c in CATEGORICAL_COLUMNS if c in feature_cols]
    x_tr_pd = prepare_lgb_matrix(df_train, lookups, feature_cols)
    x_va_pd = prepare_lgb_matrix(df_val, lookups, feature_cols)

    params = dict(lgb_params)
    params.update(
        {
            "seed": seed,
            "bagging_seed": seed,
            "feature_fraction_seed": seed,
        }
    )

    dtrain = lgb.Dataset(
        x_tr_pd,
        label=y_train,
        categorical_feature=active_cats,
        free_raw_data=False,
    )
    dval = lgb.Dataset(
        x_va_pd,
        label=y_val,
        categorical_feature=active_cats,
        reference=dtrain,
        free_raw_data=False,
    )
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
    )
    val_probs = np.asarray(booster.predict(x_va_pd), dtype=np.float64)
    metrics = compute_metrics(y_val, val_probs, base_rate=float(np.mean(y_train)))
    metrics["best_iteration"] = float(booster.current_iteration())
    return metrics


def _render_ablations_md(
    config_name: str,
    used_pseudo_val: bool,
    train_rows_used: int,
    train_rows_total: int,
    val_rows: int,
    variant_rows: list[dict[str, Any]],
    trial_rows: list[dict[str, Any]],
    best_variant: str,
    chosen_features: tuple[str, ...],
    chosen_params: dict[str, Any],
    best_val_metrics: dict[str, float],
) -> str:
    """Render ``docs/ABLATIONS.md`` with variant table, search trials, and justification."""
    lines: list[str] = [
        "# Feature Ablation & Hyperparameter Search (Validation Only)",
        "",
        f"- **Config**: `{config_name}`",
        f"- **Training Subsample**: {train_rows_used:,} / {train_rows_total:,} rows "
        f"(scored on full validation split: {val_rows:,} rows)",
        "- **Selection Rule**: Pick the LightGBM variant with the fewest features whose "
        "validation ROC-AUC is within `0.001` of the best, tie-breaking by lower "
        "validation ECE.",
        "- **Test Set Access**: None (`features_test.parquet` is never read).",
    ]
    if used_pseudo_val:
        lines.append(
            "- **Note**: `sample` config has no `features_val.parquet`; used the last 20% of "
            "`features_train.parquet` as a pseudo-validation slice. Results on `sample` are "
            "not meaningful for final model selection."
        )

    lines.extend(
        [
            "",
            "## 1. Feature Ablation Variants (Validation Set)",
            "",
            "| Variant | Features | ROC-AUC | PR-AUC | Brier | ECE | Elapsed (s) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in variant_rows:
        lines.append(
            f"| `{row['variant']}` | {row['n_features']} | {row['roc_auc']:.4f} | "
            f"{row['pr_auc']:.4f} | {row['brier']:.4f} | {row['ece']:.4f} | "
            f"{row['elapsed_s']:.2f} |"
        )

    lines.extend(
        [
            "",
            f"## 2. Seeded Random Search on `{best_variant}` (Validation Set)",
            "",
            "| Trial | `num_leaves` | `min_data_in_leaf` | `feature_fraction` | "
            "`lambda_l2` | `learning_rate` | ROC-AUC | PR-AUC | Brier | ECE |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for t in trial_rows:
        p = t["params"]
        lines.append(
            f"| `{t['trial']}` | {p['num_leaves']} | {p['min_data_in_leaf']} | "
            f"{p['feature_fraction']} | {p['lambda_l2']} | {p['learning_rate']} | "
            f"{t['roc_auc']:.4f} | {t['pr_auc']:.4f} | {t['brier']:.4f} | {t['ece']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Chosen Configuration & Justification",
            "",
            f"- **Best Variant**: `{best_variant}` ({len(chosen_features)} features)",
            f"- **Validation Metrics**: ROC-AUC={best_val_metrics['roc_auc']:.4f}, "
            f"PR-AUC={best_val_metrics['pr_auc']:.4f}, "
            f"Brier={best_val_metrics['brier']:.4f}, ECE={best_val_metrics['ece']:.4f}",
            f"- **Features**: {', '.join(f'`{c}`' for c in chosen_features)}",
            "",
            f"We selected `{best_variant}` after comparing all feature-ablation variants "
            f"(a–g) and {len(trial_rows)} regularized LightGBM random-search trials strictly "
            f"on the validation split. Regularization (`min_data_in_leaf="
            f"{chosen_params['min_data_in_leaf']}`, `lambda_l2={chosen_params['lambda_l2']}`, "
            f"`cat_smooth={chosen_params['cat_smooth']}`) combined with early stopping prevents "
            f"memorizing high-cardinality airport/day-of-month noise while maximizing "
            f"out-of-time validation ROC-AUC and preserving calibrated probability estimates.",
            "",
        ]
    )
    return "\n".join(lines)


def select_best_variant(
    variant_rows: list[dict[str, Any]],
    auc_tol: float = 0.001,
) -> dict[str, Any]:
    """Pick the LightGBM variant with fewest features within ``auc_tol`` of best AUC."""
    lgb_only = [r for r in variant_rows if r["variant"] != "g_logistic_regression"]
    best_auc: float = max(float(r["roc_auc"]) for r in lgb_only)
    within_tol = [r for r in lgb_only if (best_auc - float(r["roc_auc"])) <= auc_tol]
    return min(within_tol, key=lambda r: (int(r["n_features"]), float(r["ece"])))


def run_ablation(config: AblationConfig) -> AblationResult:
    """Run validation-only feature ablations and seeded random search."""
    train_pq: Path = config.processed_dir / "features_train.parquet"
    val_pq: Path = config.processed_dir / "features_val.parquet"
    lookups_path: Path = config.artifacts_dir / "lookups.json"

    if not train_pq.exists():
        raise FileNotFoundError(f"Training features not found: {train_pq}")
    if not lookups_path.exists():
        raise FileNotFoundError(f"Lookups not found: {lookups_path}")

    lookups: dict[str, Any] = load_lookups(lookups_path)
    df_train_all: pl.DataFrame = pl.read_parquet(train_pq)

    used_pseudo_val: bool = False
    if val_pq.exists() and config.config_name == "default":
        df_train_full = df_train_all
        df_val = pl.read_parquet(val_pq)
    else:
        used_pseudo_val = True
        split_idx: int = max(1, int(df_train_all.height * 0.8))
        df_train_full = df_train_all.slice(0, split_idx)
        df_val = df_train_all.slice(split_idx, df_train_all.height - split_idx)

    train_rows_total: int = df_train_full.height
    if config.train_sample > 0 and df_train_full.height > config.train_sample:
        df_train = df_train_full.sample(
            n=config.train_sample,
            with_replacement=False,
            shuffle=True,
            seed=config.random_seed,
        )
    else:
        df_train = df_train_full

    y_train: npt.NDArray[np.int8] = df_train[TARGET_COLUMN].to_numpy().astype(np.int8)
    y_val: npt.NDArray[np.int8] = df_val[TARGET_COLUMN].to_numpy().astype(np.int8)

    variants = build_ablation_variants()
    variant_rows: list[dict[str, Any]] = []

    for vname, cols in variants.items():
        t0 = time.perf_counter()
        m = _eval_lgb_variant(
            df_train=df_train,
            y_train=y_train,
            df_val=df_val,
            y_val=y_val,
            lookups=lookups,
            feature_cols=cols,
            lgb_params=DEFAULT_LGB_PARAMS,
            num_boost_round=config.num_boost_round,
            early_stopping_rounds=config.early_stopping_rounds,
            seed=config.random_seed,
        )
        elapsed_s = time.perf_counter() - t0
        variant_rows.append(
            {
                "variant": vname,
                "n_features": len(cols),
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "brier": m["brier"],
                "ece": m["ece"],
                "elapsed_s": elapsed_s,
            }
        )

    # (g) Logistic regression baseline on all 18 features
    t0_lr = time.perf_counter()
    logreg_probs = train_logistic_baseline(
        df_train.select(list(FEATURE_COLUMNS)),
        y_train,
        df_val.select(list(FEATURE_COLUMNS)),
        seed=config.random_seed,
        feature_columns=FEATURE_COLUMNS,
    )
    logreg_m = compute_metrics(y_val, logreg_probs, base_rate=float(np.mean(y_train)))
    variant_rows.append(
        {
            "variant": "g_logistic_regression",
            "n_features": len(FEATURE_COLUMNS),
            "roc_auc": logreg_m["roc_auc"],
            "pr_auc": logreg_m["pr_auc"],
            "brier": logreg_m["brier"],
            "ece": logreg_m["ece"],
            "elapsed_s": time.perf_counter() - t0_lr,
        }
    )

    best_variant_row = select_best_variant(variant_rows, auc_tol=0.001)
    best_variant: str = str(best_variant_row["variant"])
    chosen_features: tuple[str, ...] = variants[best_variant]

    # Seeded random search (max 20 trials) on best LightGBM variant
    rng = np.random.default_rng(config.random_seed)
    n_trials: int = min(config.n_trials, 20)
    search_space: dict[str, list[Any]] = {
        "num_leaves": [31, 63, 127],
        "min_data_in_leaf": [200, 500, 1000],
        "feature_fraction": [0.6, 0.8, 1.0],
        "lambda_l2": [10.0, 25.0, 50.0],
        "learning_rate": [0.03, 0.05, 0.08],
    }

    trial_rows: list[dict[str, Any]] = []
    seen_combos: set[tuple[Any, ...]] = set()
    for trial_idx in range(1, n_trials + 1):
        for _ in range(10):
            combo = (
                int(rng.choice(search_space["num_leaves"])),
                int(rng.choice(search_space["min_data_in_leaf"])),
                float(rng.choice(search_space["feature_fraction"])),
                float(rng.choice(search_space["lambda_l2"])),
                float(rng.choice(search_space["learning_rate"])),
            )
            if combo not in seen_combos:
                seen_combos.add(combo)
                break

        trial_params: dict[str, Any] = dict(DEFAULT_LGB_PARAMS)
        trial_params.update(
            {
                "num_leaves": combo[0],
                "min_data_in_leaf": combo[1],
                "feature_fraction": combo[2],
                "lambda_l2": combo[3],
                "learning_rate": combo[4],
            }
        )
        tm = _eval_lgb_variant(
            df_train=df_train,
            y_train=y_train,
            df_val=df_val,
            y_val=y_val,
            lookups=lookups,
            feature_cols=chosen_features,
            lgb_params=trial_params,
            num_boost_round=config.num_boost_round,
            early_stopping_rounds=config.early_stopping_rounds,
            seed=config.random_seed,
        )
        trial_rows.append(
            {
                "trial": f"trial_{trial_idx:02d}",
                "params": trial_params,
                "roc_auc": tm["roc_auc"],
                "pr_auc": tm["pr_auc"],
                "brier": tm["brier"],
                "ece": tm["ece"],
            }
        )

    best_trial = max(trial_rows, key=lambda t: float(t["roc_auc"]))
    chosen_params: dict[str, Any] = dict(best_trial["params"])

    config.artifacts_dir.mkdir(parents=True, exist_ok=True)
    chosen_config_path: Path = config.artifacts_dir / "chosen_config.json"
    chosen_config_path.write_text(
        json.dumps(
            {
                "config_name": config.config_name,
                "best_variant": best_variant,
                "feature_columns": list(chosen_features),
                "lgb_params": chosen_params,
                "train_rows_used": df_train.height,
                "train_rows_total": train_rows_total,
                "val_metrics": {
                    "roc_auc": best_trial["roc_auc"],
                    "pr_auc": best_trial["pr_auc"],
                    "brier": best_trial["brier"],
                    "ece": best_trial["ece"],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    doc_md: str = _render_ablations_md(
        config_name=config.config_name,
        used_pseudo_val=used_pseudo_val,
        train_rows_used=df_train.height,
        train_rows_total=train_rows_total,
        val_rows=df_val.height,
        variant_rows=variant_rows,
        trial_rows=trial_rows,
        best_variant=best_variant,
        chosen_features=chosen_features,
        chosen_params=chosen_params,
        best_val_metrics={
            "roc_auc": float(best_trial["roc_auc"]),
            "pr_auc": float(best_trial["pr_auc"]),
            "brier": float(best_trial["brier"]),
            "ece": float(best_trial["ece"]),
        },
    )
    config.ablations_doc_path.parent.mkdir(parents=True, exist_ok=True)
    config.ablations_doc_path.write_text(doc_md, encoding="utf-8")

    return AblationResult(
        variant_rows=variant_rows,
        trial_rows=trial_rows,
        best_variant=best_variant,
        chosen_features=chosen_features,
        chosen_params=chosen_params,
        chosen_config_path=chosen_config_path,
        ablations_doc_path=config.ablations_doc_path,
    )


def build_parser() -> argparse.ArgumentParser:
    """Create argument parser for the validation-only ablation CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m flightdelay.train.ablate",
        description="Run feature ablations and random search on validation split only.",
    )
    parser.add_argument(
        "--config",
        choices=("default", "sample"),
        default="default",
        help="Dataset split configuration.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=20,
        help="Number of random search trials (max 20).",
    )
    parser.add_argument(
        "--train-sample",
        type=int,
        default=2_000_000,
        help="Max training rows to subsample for ablations/search (default 2,000,000).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run ablation CLI and print variant table and chosen config."""
    args: argparse.Namespace = build_parser().parse_args(argv)
    res: AblationResult = run_ablation(
        AblationConfig(
            config_name=args.config,
            train_sample=args.train_sample,
            n_trials=min(args.trials, 20),
        )
    )

    print("\nValidation Ablation Results:")
    for r in res.variant_rows:
        print(
            f"  {r['variant']:<30} n={r['n_features']:<2} "
            f"AUC={r['roc_auc']:.4f}  PR-AUC={r['pr_auc']:.4f}  "
            f"Brier={r['brier']:.4f}  ECE={r['ece']:.4f}  "
            f"time={r['elapsed_s']:.2f}s"
        )

    print(f"\nBest Variant: {res.best_variant} ({len(res.chosen_features)} features)")
    print(f"Chosen Config saved to: {res.chosen_config_path}")
    print(f"Ablations report saved to: {res.ablations_doc_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
