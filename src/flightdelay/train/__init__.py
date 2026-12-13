"""Model training and ablation subpackage."""

from flightdelay.train.trainer import (
    DEFAULT_LGB_PARAMS,
    TrainConfig,
    TrainResult,
    apply_calibrator,
    fit_isotonic_calibrator,
    prepare_lgb_matrix,
    train,
    train_logistic_baseline,
)

__all__: list[str] = [
    "DEFAULT_LGB_PARAMS",
    "TrainConfig",
    "TrainResult",
    "apply_calibrator",
    "fit_isotonic_calibrator",
    "prepare_lgb_matrix",
    "train",
    "train_logistic_baseline",
]
