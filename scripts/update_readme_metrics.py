"""Populate the Results metrics table in README.md from artifacts/metrics.json."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_METRICS_PATH: Path = REPO_ROOT / "artifacts/metrics.json"
DEFAULT_README_PATH: Path = REPO_ROOT / "README.md"

START_MARKER: str = "<!-- METRICS_START -->"
END_MARKER: str = "<!-- METRICS_END -->"


def render_metrics_table(metrics_data: dict[str, Any]) -> str:
    """Render a Markdown table of test-set model metrics from metrics.json."""
    test_metrics: dict[str, dict[str, float]] = metrics_data.get("test", {})
    lines: list[str] = [
        "| Model | ROC-AUC | PR-AUC | Brier | Log Loss | ECE | Brier Skill | Top-10% Lift |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model_name, m in test_metrics.items():
        lines.append(
            f"| `{model_name}` | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | "
            f"{m['brier']:.4f} | {m['log_loss']:.4f} | {m['ece']:.4f} | "
            f"{m['brier_skill_score']:.4f} | {m['top_decile_lift']:.2f}x |"
        )
    return "\n".join(lines)


def update_readme_metrics(
    metrics_path: Path = DEFAULT_METRICS_PATH,
    readme_path: Path = DEFAULT_README_PATH,
) -> Path:
    """Replace content between METRICS_START and METRICS_END in README.md."""
    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")
    if not readme_path.exists():
        raise FileNotFoundError(f"README file not found: {readme_path}")

    metrics_data: dict[str, Any] = json.loads(metrics_path.read_text(encoding="utf-8"))
    table_md: str = render_metrics_table(metrics_data)

    content: str = readme_path.read_text(encoding="utf-8")
    if START_MARKER not in content or END_MARKER not in content:
        raise ValueError(f"README.md must contain {START_MARKER} and {END_MARKER}")

    before, rest = content.split(START_MARKER, 1)
    _, after = rest.split(END_MARKER, 1)
    updated: str = f"{before}{START_MARKER}\n{table_md}\n{END_MARKER}{after}"
    readme_path.write_text(updated, encoding="utf-8")
    return readme_path


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint to update README.md metrics from artifacts/metrics.json."""
    parser = argparse.ArgumentParser(description="Update README.md metrics table.")
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--readme", type=Path, default=DEFAULT_README_PATH)
    args: argparse.Namespace = parser.parse_args(argv)
    out = update_readme_metrics(args.metrics, args.readme)
    print(f"Updated metrics table in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
