"""Model evaluation metrics, subgroup slicing, and diagnostic plotting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl


def _roc_curve_np(
    y_true: npt.NDArray[np.int8],
    y_prob: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Compute exact (fpr, tpr) curve using pure NumPy, handling ties."""
    order = np.argsort(y_prob, kind="mergesort")[::-1]
    y_sorted = y_true[order]
    p_sorted = y_prob[order]

    distinct_mask = np.r_[np.diff(p_sorted) != 0, True]
    tps = np.cumsum(y_sorted)[distinct_mask].astype(np.float64)
    fps = (np.cumsum(1 - y_sorted)[distinct_mask]).astype(np.float64)

    total_pos: float = float(tps[-1]) if len(tps) > 0 else 0.0
    total_neg: float = float(fps[-1]) if len(fps) > 0 else 0.0

    tpr = np.r_[0.0, tps / total_pos] if total_pos > 0.0 else np.zeros(len(tps) + 1)
    fpr = np.r_[0.0, fps / total_neg] if total_neg > 0.0 else np.zeros(len(fps) + 1)
    return fpr, tpr


def _roc_auc_np(
    y_true: npt.NDArray[np.int8],
    y_prob: npt.NDArray[np.float64],
) -> float:
    """Compute exact ROC-AUC via trapezoidal integration."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr = _roc_curve_np(y_true, y_prob)
    return float(np.trapezoid(tpr, fpr))


def _pr_curve_np(
    y_true: npt.NDArray[np.int8],
    y_prob: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Compute exact (precision, recall) curve using pure NumPy."""
    order = np.argsort(y_prob, kind="mergesort")[::-1]
    y_sorted = y_true[order]
    p_sorted = y_prob[order]

    distinct_mask = np.r_[np.diff(p_sorted) != 0, True]
    tps = np.cumsum(y_sorted)[distinct_mask].astype(np.float64)
    fps = np.cumsum(1 - y_sorted)[distinct_mask].astype(np.float64)

    total_pos: float = float(tps[-1]) if len(tps) > 0 else 0.0
    precision = tps / np.maximum(tps + fps, 1.0)
    recall = tps / total_pos if total_pos > 0.0 else np.zeros_like(tps)

    return np.r_[precision[::-1], 1.0], np.r_[recall[::-1], 0.0]


def _average_precision_np(
    y_true: npt.NDArray[np.int8],
    y_prob: npt.NDArray[np.float64],
) -> float:
    """Compute exact average precision (PR-AUC) matching sklearn's definition."""
    if len(np.unique(y_true)) < 2:
        return 0.0
    precision, recall = _pr_curve_np(y_true, y_prob)
    return float(-np.sum(np.diff(recall) * precision[:-1]))


def expected_calibration_error(
    y_true: npt.NDArray[np.int_ | np.bool_],
    y_prob: npt.NDArray[np.floating[Any]],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) across equal-width probability bins.

    Args:
        y_true: Binary ground-truth labels (``0`` or ``1``).
        y_prob: Predicted probabilities in ``[0.0, 1.0]``.
        n_bins: Number of equal-width bins in ``[0.0, 1.0]``.

    Returns:
        Scalar Expected Calibration Error in ``[0.0, 1.0]``.
    """
    y_t: npt.NDArray[np.float64] = np.asarray(y_true, dtype=np.float64)
    y_p: npt.NDArray[np.float64] = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n: int = len(y_t)
    if n == 0:
        return 0.0

    bin_edges: npt.NDArray[np.float64] = np.linspace(0.0, 1.0, n_bins + 1)
    ece: float = 0.0
    for idx in range(n_bins):
        low: float = float(bin_edges[idx])
        high: float = float(bin_edges[idx + 1])
        if idx == n_bins - 1:
            mask = (y_p >= low) & (y_p <= high)
        else:
            mask = (y_p >= low) & (y_p < high)
        count: int = int(np.sum(mask))
        if count > 0:
            acc: float = float(np.mean(y_t[mask]))
            conf: float = float(np.mean(y_p[mask]))
            ece += (count / n) * abs(acc - conf)
    return float(ece)


def compute_metrics(
    y_true: npt.NDArray[np.int_ | np.bool_],
    y_prob: npt.NDArray[np.floating[Any]],
    base_rate: float | None = None,
) -> dict[str, float]:
    """Compute discrimination, calibration, skill, and lift metrics.

    Args:
        y_true: Binary ground-truth labels (``0`` or ``1``).
        y_prob: Predicted probabilities in ``[0.0, 1.0]``.
        base_rate: Optional training-set base rate for ``brier_skill_score``.
            Defaults to the empirical mean of ``y_true``.

    Returns:
        Dictionary with ``roc_auc``, ``pr_auc``, ``brier``, ``log_loss``,
        ``ece``, ``brier_skill_score``, and ``top_decile_lift``.
    """
    y_t: npt.NDArray[np.int8] = np.asarray(y_true, dtype=np.int8)
    y_p: npt.NDArray[np.float64] = np.clip(
        np.asarray(y_prob, dtype=np.float64), 1e-15, 1.0 - 1e-15
    )

    roc_auc: float = _roc_auc_np(y_t, y_p)
    pr_auc: float = _average_precision_np(y_t, y_p)
    brier: float = float(np.mean((y_t.astype(np.float64) - y_p) ** 2))
    ll: float = float(-np.mean(y_t * np.log(y_p) + (1 - y_t) * np.log(1.0 - y_p)))
    ece: float = expected_calibration_error(y_t, y_p, n_bins=10)

    ref_rate: float = base_rate if base_rate is not None else float(np.mean(y_t))
    brier_ref: float = float(np.mean((y_t.astype(np.float64) - ref_rate) ** 2))
    bss: float = (1.0 - brier / brier_ref) if brier_ref > 0.0 else 0.0

    overall_rate: float = float(np.mean(y_t))
    n_total: int = len(y_t)
    if overall_rate > 0.0 and n_total > 0:
        k: float = 0.10 * n_total
        order = np.argsort(y_p, kind="mergesort")[::-1]
        p_desc = y_p[order]
        y_desc = y_t[order]

        expected_pos: float = 0.0
        taken: float = 0.0
        idx: int = 0
        while idx < n_total and taken < k:
            cur_p: float = float(p_desc[idx])
            end: int = idx + 1
            while end < n_total and float(p_desc[end]) == cur_p:
                end += 1
            group_count: int = end - idx
            group_pos: float = float(np.sum(y_desc[idx:end]))
            if taken + group_count <= k:
                expected_pos += group_pos
                taken += group_count
            else:
                rem: float = k - taken
                expected_pos += group_pos * (rem / group_count)
                taken = k
                break
            idx = end

        top_rate: float = expected_pos / k
        lift: float = top_rate / overall_rate
    else:
        lift = 0.0

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier,
        "log_loss": ll,
        "ece": ece,
        "brier_skill_score": bss,
        "top_decile_lift": lift,
    }


def _dep_hour_bucket_expr() -> pl.Expr:
    """Bucket ``crs_dep_hour`` into night, morning, afternoon, or evening."""
    h = pl.col("crs_dep_hour")
    return (
        pl.when(h < 6)
        .then(pl.lit("night (00-05)"))
        .when(h < 12)
        .then(pl.lit("morning (06-11)"))
        .when(h < 18)
        .then(pl.lit("afternoon (12-17)"))
        .otherwise(pl.lit("evening (18-23)"))
    )


def slice_metrics(
    df: pl.DataFrame,
    y_true: npt.NDArray[np.int_ | np.bool_],
    y_prob: npt.NDArray[np.floating[Any]],
    by: str,
    min_rows: int = 1000,
) -> list[dict[str, object]]:
    """Compute ROC-AUC and late rate per subgroup, skipping slices with < ``min_rows``.

    Args:
        df: Feature DataFrame aligned with ``y_true`` and ``y_prob``.
        y_true: Binary ground-truth labels.
        y_prob: Predicted probabilities.
        by: Slice dimension: ``"airline"``, ``"dep_hour_bucket"``, or ``"month"``.
        min_rows: Minimum row threshold to include a slice.

    Returns:
        List of slice metric dictionaries sorted by descending row count.
    """
    if by == "airline":
        slice_col: pl.Expr = pl.col("airline").cast(pl.String)
    elif by == "dep_hour_bucket":
        slice_col = _dep_hour_bucket_expr()
    elif by == "month":
        slice_col = pl.col("month").cast(pl.String)
    else:
        raise ValueError(f"Unsupported slice dimension: {by!r}")

    work: pl.DataFrame = pl.DataFrame(
        {
            "_slice": df.select(slice_col.alias("_slice"))["_slice"],
            "_y": pl.Series("_y", np.asarray(y_true, dtype=np.int8)),
            "_p": pl.Series("_p", np.asarray(y_prob, dtype=np.float64)),
        }
    )

    results: list[dict[str, object]] = []
    for (slice_val,), group in work.group_by(["_slice"], maintain_order=False):
        if group.height < min_rows:
            continue
        y_g = group["_y"].to_numpy().astype(np.int8)
        p_g = group["_p"].to_numpy().astype(np.float64)
        auc: float = _roc_auc_np(y_g, p_g)
        results.append(
            {
                "slice": str(slice_val),
                "rows": int(group.height),
                "late_rate": float(np.mean(y_g)),
                "roc_auc": auc,
            }
        )

    results.sort(key=lambda r: int(r["rows"]), reverse=True)  # type: ignore[arg-type]
    return results


def _calibration_bins_np(
    y_true: npt.NDArray[np.int_ | np.bool_],
    y_prob: npt.NDArray[np.floating[Any]],
    n_bins: int = 10,
) -> tuple[list[float], list[float]]:
    """Compute (mean_pred, frac_pos) across uniform bins."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    means: list[float] = []
    fracs: list[float] = []
    for idx in range(n_bins):
        low, high = float(edges[idx]), float(edges[idx + 1])
        mask = (y_p >= low) & (y_p <= high) if idx == n_bins - 1 else (y_p >= low) & (y_p < high)
        if np.any(mask):
            means.append(float(np.mean(y_p[mask])))
            fracs.append(float(np.mean(y_t[mask])))
    return means, fracs


def plot_calibration_curve(
    y_true: npt.NDArray[np.int_ | np.bool_],
    prob_before: npt.NDArray[np.floating[Any]],
    prob_after: npt.NDArray[np.floating[Any]] | None,
    out_path: Path,
) -> Path:
    """Save calibration reliability curve (before vs after calibration) as PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")

    mean_pred, frac_pos = _calibration_bins_np(y_true, prob_before, n_bins=10)
    ax.plot(mean_pred, frac_pos, marker="o", label="LightGBM (raw)")

    if prob_after is not None:
        mean_cal, frac_cal = _calibration_bins_np(y_true, prob_after, n_bins=10)
        ax.plot(mean_cal, frac_cal, marker="s", label="LightGBM (calibrated)")

    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration Curve (10 bins)")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_roc_curve(
    y_true: npt.NDArray[np.int_ | np.bool_],
    curves: dict[str, npt.NDArray[np.floating[Any]]],
    out_path: Path,
) -> Path:
    """Save multi-model ROC curve comparison as PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y_t = np.asarray(y_true, dtype=np.int8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Random (0.500)")

    for label, probs in curves.items():
        p_arr = np.asarray(probs, dtype=np.float64)
        fpr, tpr = _roc_curve_np(y_t, p_arr)
        auc = _roc_auc_np(y_t, p_arr)
        # Downsample very large curves for fast rendering
        step = max(1, len(fpr) // 1000)
        ax.plot(fpr[::step], tpr[::step], label=f"{label} ({auc:.3f})")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve (Test Set)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_pr_curve(
    y_true: npt.NDArray[np.int_ | np.bool_],
    curves: dict[str, npt.NDArray[np.floating[Any]]],
    out_path: Path,
) -> Path:
    """Save multi-model Precision-Recall curve comparison as PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y_t = np.asarray(y_true, dtype=np.int8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    prevalence: float = float(np.mean(y_t))
    ax.axhline(prevalence, color="k", linestyle="--", label=f"Baseline ({prevalence:.3f})")

    for label, probs in curves.items():
        p_arr = np.asarray(probs, dtype=np.float64)
        precision, recall = _pr_curve_np(y_t, p_arr)
        ap = _average_precision_np(y_t, p_arr)
        step = max(1, len(recall) // 1000)
        ax.plot(recall[::step], precision[::step], label=f"{label} (AP={ap:.3f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve (Test Set)")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_feature_importance(
    feature_names: list[str] | tuple[str, ...],
    gains: npt.NDArray[np.floating[Any]],
    out_path: Path,
    top_n: int = 18,
) -> Path:
    """Save horizontal bar chart of LightGBM feature importance by gain as PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    order = np.argsort(gains)[::-1][:top_n][::-1]
    names_sorted = [feature_names[int(i)] for i in order]
    gains_sorted = [float(gains[int(i)]) for i in order]

    fig, ax = plt.subplots(figsize=(8, max(4, len(names_sorted) * 0.35)))
    ax.barh(names_sorted, gains_sorted)
    ax.set_xlabel("Total Gain")
    ax.set_title("LightGBM Feature Importance (Gain)")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
