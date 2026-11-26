"""Non-parametric statistical inference for patient-level ultrasound evaluation.

Implements class- and fold-stratified patient bootstrap confidence intervals,
two-sided paired patient permutation tests, and the exact scale-invariant fast
DeLong test (Sun & Xu, 2014) using pure NumPy and SciPy.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy import stats

from echinomil.evaluation.metrics import (
    DEFAULT_THRESHOLD,
    brier_score,
    compute_auprc,
    compute_auroc,
    compute_binary_metrics,
    expected_calibration_error,
    negative_log_likelihood,
)


MetricFn = Callable[[np.ndarray, np.ndarray], float]


def _resolve_metric_fn(metric: str | MetricFn, threshold: float = DEFAULT_THRESHOLD) -> tuple[str, MetricFn]:
    if callable(metric):
        return getattr(metric, "__name__", "custom_metric"), metric
    key = str(metric).lower()
    mapping: dict[str, MetricFn] = {
        "auroc": compute_auroc,
        "roc_auc": compute_auroc,
        "auc": compute_auroc,
        "auprc": compute_auprc,
        "ap": compute_auprc,
        "average_precision": compute_auprc,
        "brier": brier_score,
        "nll": negative_log_likelihood,
        "ece": expected_calibration_error,
        "accuracy": lambda y, p: float(compute_binary_metrics(y, p, threshold=threshold)["accuracy"]),
        "sensitivity": lambda y, p: float(compute_binary_metrics(y, p, threshold=threshold)["sensitivity"]),
        "specificity": lambda y, p: float(compute_binary_metrics(y, p, threshold=threshold)["specificity"]),
        "f1": lambda y, p: float(compute_binary_metrics(y, p, threshold=threshold)["f1"]),
        "ppv": lambda y, p: float(compute_binary_metrics(y, p, threshold=threshold)["ppv"]),
        "npv": lambda y, p: float(compute_binary_metrics(y, p, threshold=threshold)["npv"]),
    }
    if key not in mapping:
        raise ValueError(f"Unsupported metric name: {metric!r}")
    return key, mapping[key]


def _validate_arrays(
    y_true: Sequence[int] | np.ndarray,
    *score_arrays: Sequence[float] | np.ndarray,
    folds: Sequence[int] | np.ndarray | None = None,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray | None]:
    y = np.asarray(y_true, dtype=np.int64)
    if y.ndim != 1 or len(y) == 0:
        raise ValueError("y_true must be a non-empty 1D array")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must contain only 0 (AE) and 1 (CE)")
    arrays: list[np.ndarray] = []
    for arr in score_arrays:
        vec = np.asarray(arr, dtype=np.float64)
        if vec.ndim != 1 or len(vec) != len(y):
            raise ValueError("All prediction arrays must be 1D and match y_true length")
        if not np.isfinite(vec).all():
            raise ValueError("Prediction arrays must contain only finite values")
        arrays.append(vec)
    fold_arr: np.ndarray | None = None
    if folds is not None:
        fold_arr = np.asarray(folds, dtype=np.int64)
        if fold_arr.ndim != 1 or len(fold_arr) != len(y):
            raise ValueError("folds must be a 1D array matching y_true length")
    return y, arrays, fold_arr


def _stratified_sample_indices(
    labels: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    chunks = []
    for cls in (0, 1):
        idx = np.flatnonzero(labels == cls)
        if len(idx) == 0:
            raise ValueError("Stratified bootstrap requires both AE (0) and CE (1) classes")
        chunks.append(idx[rng.integers(0, len(idx), size=len(idx))])
    return np.concatenate(chunks)


def _evaluate_metric(
    y: np.ndarray,
    p: np.ndarray,
    metric_fn: MetricFn,
    folds: np.ndarray | None,
) -> float:
    if folds is None:
        return float(metric_fn(y, p))
    vals = []
    for fold_id in np.unique(folds):
        mask = folds == fold_id
        vals.append(float(metric_fn(y[mask], p[mask])))
    if not np.isfinite(vals).all():
        return float("nan")
    return float(np.mean(vals))


def stratified_bootstrap_ci(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    metric: str | MetricFn = compute_auroc,
    *,
    n_boot: int = 2000,
    seed: int = 44,
    confidence: float = 0.95,
    folds: Sequence[int] | np.ndarray | None = None,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Compute class-stratified (and optionally fold-stratified) bootstrap percentile CI.

    When ``folds`` is provided, resampling preserves class counts within each
    outer fold and summarizes the metric as the per-fold mean.
    """
    n_boot = int(n_boot)
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly in (0, 1)")

    metric_name, metric_fn = _resolve_metric_fn(metric, threshold=threshold)
    y, [p], fold_arr = _validate_arrays(y_true, y_prob, folds=folds)
    point = _evaluate_metric(y, p, metric_fn, fold_arr)

    rng = np.random.default_rng(int(seed))
    samples: list[float] = []
    if fold_arr is None:
        for _ in range(n_boot):
            idx = _stratified_sample_indices(y, rng)
            val = float(metric_fn(y[idx], p[idx]))
            if np.isfinite(val):
                samples.append(val)
    else:
        unique_folds = np.unique(fold_arr)
        fold_slices = [(y[fold_arr == f], p[fold_arr == f]) for f in unique_folds]
        for _ in range(n_boot):
            fold_vals = []
            valid = True
            for yf, pf in fold_slices:
                idx = _stratified_sample_indices(yf, rng)
                val = float(metric_fn(yf[idx], pf[idx]))
                if not np.isfinite(val):
                    valid = False
                    break
                fold_vals.append(val)
            if valid:
                samples.append(float(np.mean(fold_vals)))

    if not samples:
        raise ValueError("No estimable bootstrap replicates")

    alpha = 1.0 - confidence
    arr = np.asarray(samples, dtype=np.float64)
    return {
        "metric": metric_name,
        "point": float(point),
        "ci_low": float(np.percentile(arr, 100.0 * alpha / 2.0)),
        "ci_high": float(np.percentile(arr, 100.0 * (1.0 - alpha / 2.0))),
        "confidence": float(confidence),
        "n_boot": n_boot,
        "n_success": len(samples),
        "seed": int(seed),
        "stratification": "fold_and_class" if fold_arr is not None else "class",
    }


def paired_stratified_bootstrap(
    y_true: Sequence[int] | np.ndarray,
    probs_a: Sequence[float] | np.ndarray,
    probs_b: Sequence[float] | np.ndarray,
    metric: str | MetricFn = compute_auroc,
    *,
    n_boot: int = 2000,
    seed: int = 44,
    confidence: float = 0.95,
    folds: Sequence[int] | np.ndarray | None = None,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Paired class-stratified (and optionally fold-stratified) bootstrap for ``A - B``.

    Applies identical resampled patient indices simultaneously to ``probs_a``
    and ``probs_b``.
    """
    n_boot = int(n_boot)
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly in (0, 1)")

    metric_name, metric_fn = _resolve_metric_fn(metric, threshold=threshold)
    y, [pa, pb], fold_arr = _validate_arrays(y_true, probs_a, probs_b, folds=folds)
    point_a = _evaluate_metric(y, pa, metric_fn, fold_arr)
    point_b = _evaluate_metric(y, pb, metric_fn, fold_arr)
    point_diff = float(point_a - point_b)

    rng = np.random.default_rng(int(seed))
    samples_a: list[float] = []
    samples_b: list[float] = []
    diffs: list[float] = []

    if fold_arr is None:
        for _ in range(n_boot):
            idx = _stratified_sample_indices(y, rng)
            va = float(metric_fn(y[idx], pa[idx]))
            vb = float(metric_fn(y[idx], pb[idx]))
            if np.isfinite(va) and np.isfinite(vb):
                samples_a.append(va)
                samples_b.append(vb)
                diffs.append(va - vb)
    else:
        unique_folds = np.unique(fold_arr)
        fold_slices = [
            (y[fold_arr == f], pa[fold_arr == f], pb[fold_arr == f])
            for f in unique_folds
        ]
        for _ in range(n_boot):
            fold_a, fold_b = [], []
            valid = True
            for yf, paf, pbf in fold_slices:
                idx = _stratified_sample_indices(yf, rng)
                va = float(metric_fn(yf[idx], paf[idx]))
                vb = float(metric_fn(yf[idx], pbf[idx]))
                if not (np.isfinite(va) and np.isfinite(vb)):
                    valid = False
                    break
                fold_a.append(va)
                fold_b.append(vb)
            if valid:
                ma = float(np.mean(fold_a))
                mb = float(np.mean(fold_b))
                samples_a.append(ma)
                samples_b.append(mb)
                diffs.append(ma - mb)

    if not diffs:
        raise ValueError("No estimable paired bootstrap replicates")

    alpha = 1.0 - confidence
    lo_q = 100.0 * alpha / 2.0
    hi_q = 100.0 * (1.0 - alpha / 2.0)
    arr_a = np.asarray(samples_a, dtype=np.float64)
    arr_b = np.asarray(samples_b, dtype=np.float64)
    arr_d = np.asarray(diffs, dtype=np.float64)
    return {
        "metric": metric_name,
        "point_a": float(point_a),
        "point_b": float(point_b),
        "delta_a_minus_b": point_diff,
        "ci_low": float(np.percentile(arr_d, lo_q)),
        "ci_high": float(np.percentile(arr_d, hi_q)),
        "ci_a": (float(np.percentile(arr_a, lo_q)), float(np.percentile(arr_a, hi_q))),
        "ci_b": (float(np.percentile(arr_b, lo_q)), float(np.percentile(arr_b, hi_q))),
        "confidence": float(confidence),
        "n_boot": n_boot,
        "n_success": len(diffs),
        "seed": int(seed),
        "stratification": "fold_and_class" if fold_arr is not None else "class",
    }


def paired_permutation_test(
    y_true: Sequence[int] | np.ndarray,
    probs_a: Sequence[float] | np.ndarray,
    probs_b: Sequence[float] | np.ndarray,
    metric: str | MetricFn = compute_auroc,
    *,
    n_perm: int = 2000,
    seed: int = 42017,
    folds: Sequence[int] | np.ndarray | None = None,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Two-sided paired patient-wise permutation test preserving fold and label.

    Randomly swaps each patient's paired predictions with probability 0.5 and
    computes ``P = (k + 1) / (n_perm + 1)``, where ``k`` is the count of
    permutations with ``|delta_perm| >= |delta_obs|``.
    """
    n_perm = int(n_perm)
    if n_perm <= 0:
        raise ValueError("n_perm must be positive")
    metric_name, metric_fn = _resolve_metric_fn(metric, threshold=threshold)
    y, [pa, pb], fold_arr = _validate_arrays(y_true, probs_a, probs_b, folds=folds)

    def _delta(x: np.ndarray, z: np.ndarray) -> float:
        return _evaluate_metric(y, x, metric_fn, fold_arr) - _evaluate_metric(
            y, z, metric_fn, fold_arr
        )

    observed = _delta(pa, pb)
    abs_obs = abs(observed)
    rng = np.random.default_rng(int(seed))
    exceed = 0
    n_items = len(y)
    for _ in range(n_perm):
        swap = rng.random(n_items) < 0.5
        xa = np.where(swap, pb, pa)
        xb = np.where(swap, pa, pb)
        if abs(_delta(xa, xb)) >= abs_obs - 1e-15:
            exceed += 1

    return {
        "metric": metric_name,
        "observed_delta_a_minus_b": float(observed),
        "p_value": float((exceed + 1) / (n_perm + 1)),
        "n_exceed": int(exceed),
        "n_perm": n_perm,
        "seed": int(seed),
        "fold_stratified": fold_arr is not None,
    }


def _fast_delong_components(
    y_true: np.ndarray,
    scores_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact fast DeLong AUROCs and covariance matrix (Sun & Xu, 2014).

    Parameters
    ----------
    y_true:
        1D binary labels (0/1) with at least two positives and two negatives.
    scores_matrix:
        2D array of shape ``(n_models, n_samples)`` containing finite scores.

    Returns
    -------
    aucs:
        1D array of shape ``(n_models,)``.
    cov:
        2D covariance matrix of shape ``(n_models, n_models)``.
    """
    pos_mask = y_true == 1
    neg_mask = y_true == 0
    m = int(pos_mask.sum())
    n = int(neg_mask.sum())
    if m < 2 or n < 2:
        raise ValueError(
            f"Fast DeLong variance requires >=2 positive and >=2 negative cases (got pos={m}, neg={n})"
        )

    n_models = scores_matrix.shape[0]
    v10 = np.empty((n_models, m), dtype=np.float64)
    v01 = np.empty((n_models, n), dtype=np.float64)
    aucs = np.empty(n_models, dtype=np.float64)

    for idx in range(n_models):
        pos_scores = scores_matrix[idx, pos_mask]
        neg_scores = scores_matrix[idx, neg_mask]
        tx = stats.rankdata(pos_scores, method="average")
        ty = stats.rankdata(neg_scores, method="average")
        tz = stats.rankdata(np.concatenate([pos_scores, neg_scores]), method="average")
        v10[idx] = (tz[:m] - tx) / float(n)
        v01[idx] = 1.0 - (tz[m:] - ty) / float(m)
        aucs[idx] = float(np.mean(v10[idx]))

    s10 = np.cov(v10, ddof=1)
    s01 = np.cov(v01, ddof=1)
    if n_models == 1:
        s10 = np.asarray([[float(s10)]], dtype=np.float64)
        s01 = np.asarray([[float(s01)]], dtype=np.float64)
    cov = s10 / float(m) + s01 / float(n)
    return aucs, cov


def delong_auroc_ci(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Compute exact fast DeLong AUROC standard error and two-sided Wald CI."""
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly in (0, 1)")
    y, [p], _ = _validate_arrays(y_true, y_prob)
    aucs, cov = _fast_delong_components(y, p[None, :])
    auc = float(aucs[0])
    se = math.sqrt(max(float(cov[0, 0]), 0.0))
    z_crit = float(stats.norm.ppf(0.5 + confidence / 2.0))
    return {
        "auroc": auc,
        "se": se,
        "ci_low": float(max(0.0, auc - z_crit * se)),
        "ci_high": float(min(1.0, auc + z_crit * se)),
        "confidence": float(confidence),
    }


def delong_paired_test(
    y_true: Sequence[int] | np.ndarray,
    probs_a: Sequence[float] | np.ndarray,
    probs_b: Sequence[float] | np.ndarray,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Exact two-sided scale-invariant fast DeLong test for paired AUROCs.

    Tests ``H0: AUROC(probs_a) == AUROC(probs_b)`` on the same patient cohort
    using the exact midrank structural-components algorithm (Sun & Xu, 2014).
    """
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly in (0, 1)")
    y, [pa, pb], _ = _validate_arrays(y_true, probs_a, probs_b)
    aucs, cov = _fast_delong_components(y, np.vstack([pa, pb]))

    auc_a = float(aucs[0])
    auc_b = float(aucs[1])
    delta = auc_a - auc_b
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    var_diff = max(var_diff, 0.0)
    se_a = math.sqrt(max(float(cov[0, 0]), 0.0))
    se_b = math.sqrt(max(float(cov[1, 1]), 0.0))
    se_diff = math.sqrt(var_diff)
    z_crit = float(stats.norm.ppf(0.5 + confidence / 2.0))

    if var_diff <= 1e-18:
        if abs(delta) <= 1e-12:
            z_stat = 0.0
            p_value = 1.0
        else:
            z_stat = math.copysign(math.inf, delta)
            p_value = 0.0
        ci_low = delta
        ci_high = delta
    else:
        z_stat = float(delta / se_diff)
        p_value = float(2.0 * stats.norm.sf(abs(z_stat)))
        ci_low = float(delta - z_crit * se_diff)
        ci_high = float(delta + z_crit * se_diff)

    return {
        "auroc_a": auc_a,
        "auroc_b": auc_b,
        "delta_a_minus_b": float(delta),
        "se_a": float(se_a),
        "se_b": float(se_b),
        "se_diff": float(se_diff),
        "z_stat": float(z_stat),
        "p_value": float(p_value),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "confidence": float(confidence),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
    }
