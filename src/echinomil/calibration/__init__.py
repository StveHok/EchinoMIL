"""Post-hoc temperature scaling calibration for EchinoMIL patient logits."""

from .temperature import (
    DEFAULT_THRESHOLD,
    apply_temperature,
    calibrate_fold_logits,
    ensemble_calibrated_probabilities,
    fit_temperature,
    load_temperatures,
    preserve_raw_probability_order,
    save_temperatures,
    softmax_with_temperature,
)

__all__ = [
    "DEFAULT_THRESHOLD",
    "apply_temperature",
    "calibrate_fold_logits",
    "ensemble_calibrated_probabilities",
    "fit_temperature",
    "load_temperatures",
    "preserve_raw_probability_order",
    "save_temperatures",
    "softmax_with_temperature",
]
