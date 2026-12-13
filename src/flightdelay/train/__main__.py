"""CLI entrypoint for ``python -m flightdelay.train --config sample|default``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from flightdelay.train.trainer import TrainResult, default_config_for_name, train


def build_parser() -> argparse.ArgumentParser:
    """Create argument parser for the training CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m flightdelay.train",
        description="Train baselines and LightGBM model, evaluate, and generate MODEL_CARD.md.",
    )
    parser.add_argument(
        "--config",
        choices=("sample", "default"),
        default="sample",
        help="Chronological split configuration.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run training CLI and print test metrics, top features, and saved figures."""
    args: argparse.Namespace = build_parser().parse_args(argv)
    result: TrainResult = train(default_config_for_name(args.config))

    print("\nTest Set Metrics:")
    for model_name, m in result.metrics["test"].items():
        print(
            f"  {model_name:<22} "
            f"AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}  "
            f"Brier={m['brier']:.4f}  LogLoss={m['log_loss']:.4f}  "
            f"ECE={m['ece']:.4f}  BSS={m['brier_skill_score']:.4f}  "
            f"Lift@10%={m['top_decile_lift']:.2f}x"
        )

    print("\nTop 10 Features by Gain:")
    for fname, gain in result.top_features[:10]:
        print(f"  - {fname:<26} {gain:,.1f}")

    print("\nSaved Figures:")
    for fig_path in result.figure_paths:
        print(f"  - {fig_path}")

    print(f"\nModel Card: {result.model_card_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
