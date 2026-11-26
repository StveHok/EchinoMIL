"""Evaluation metrics, statistical tests, calibration, and paper analyses."""

from echinomil.evaluation.analyses import (
    analyze_attention_deletion,
    analyze_external_cohorts,
    analyze_image_budget_curve,
    analyze_single_image_instability,
    select_deterministic_single_image_index,
)
from echinomil.evaluation.calibration_analysis import (
    fit_calibration_in_the_large,
    fit_logistic_calibration,
    matched_specificity_sensitivity,
    posthoc_logistic_recalibration,
    reliability_diagram_bins,
    threshold_referral_sweep,
)
from echinomil.evaluation.metrics import (
    DEFAULT_THRESHOLD,
    PROBABILITY_EPSILON,
    brier_score,
    compute_auprc,
    compute_auroc,
    compute_binary_metrics,
    expected_calibration_error,
    negative_log_likelihood,
    per_fold_summary,
    summarize_fold_predictions,
    wilson_ci,
)
from echinomil.evaluation.statistics import (
    delong_auroc_ci,
    delong_paired_test,
    paired_permutation_test,
    paired_stratified_bootstrap,
    stratified_bootstrap_ci,
)

__all__ = [
    "DEFAULT_THRESHOLD",
    "PROBABILITY_EPSILON",
    "analyze_attention_deletion",
    "analyze_external_cohorts",
    "analyze_image_budget_curve",
    "analyze_single_image_instability",
    "brier_score",
    "compute_auprc",
    "compute_auroc",
    "compute_binary_metrics",
    "delong_auroc_ci",
    "delong_paired_test",
    "expected_calibration_error",
    "fit_calibration_in_the_large",
    "fit_logistic_calibration",
    "matched_specificity_sensitivity",
    "negative_log_likelihood",
    "paired_permutation_test",
    "paired_stratified_bootstrap",
    "per_fold_summary",
    "posthoc_logistic_recalibration",
    "reliability_diagram_bins",
    "select_deterministic_single_image_index",
    "stratified_bootstrap_ci",
    "summarize_fold_predictions",
    "threshold_referral_sweep",
    "wilson_ci",
]
