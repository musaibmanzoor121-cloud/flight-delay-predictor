"""Model evaluation, subgroup slicing, and diagnostic plotting subpackage."""

from flightdelay.evaluate.metrics import (
    compute_metrics,
    expected_calibration_error,
    plot_calibration_curve,
    plot_feature_importance,
    plot_pr_curve,
    plot_roc_curve,
    slice_metrics,
)

__all__: list[str] = [
    "compute_metrics",
    "expected_calibration_error",
    "plot_calibration_curve",
    "plot_feature_importance",
    "plot_pr_curve",
    "plot_roc_curve",
    "slice_metrics",
]
