"""Dependency-light patient-level binary classification and calibration metrics.

All metrics use pure NumPy and SciPy with AE=0 (negative) and CE=1 (positive)
at a fixed classification threshold of 0.5 unless explicitly overridden.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy import stats


DEFAULT_THRESHOLD: float = 0.5
PROBABILITY_EPSILON: float = 1e-7


def _validate_binary_inputs(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and coerce binary labels (0/1) and probabilities in [0, 1]."""
    labels = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_prob, dtype=np.float64)
    if labels.ndim != 1 or probs.ndim != 1:
        raise ValueError("y_true and y_prob must be one-dimensional arrays")
    if len(labels) == 0 or len(labels) != len(probs):
        raise ValueError("y_true and y_prob must have the same non-zero length")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("y_true must contain only 0 (AE) and 1 (CE)")
    if not np.isfinite(probs).all():
        raise ValueError("y_prob must contain only finite values")
    if ((probs < 0.0) | (probs > 1.0)).any():
        raise ValueError("y_prob values must lie in [0, 1]")
    return labels, probs


def compute_auroc(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
) -> float:
    """Return binary ROC-AUC with half credit for ties (Mann-Whitney U).

    Returns ``NaN`` when only a single class is present.
    """
    labels, probs = _validate_binary_inputs(y_true, y_prob)
    n_pos = int((labels == 1).sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(probs, method="average")
    pos_rank_sum = float(ranks[labels == 1].sum())
    u_stat = pos_rank_sum - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))


def compute_auprc(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
) -> float:
    """Return non-interpolated binary average precision (AUPRC) with stable ties.

    Returns ``NaN`` when no positive (CE) cases are present.
    """
    labels, probs = _validate_binary_inputs(y_true, y_prob)
    positives = int((labels == 1).sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-probs, kind="mergesort")
    ordered_labels = labels[order]
    ordered_probs = probs[order]
    distinct = np.where(np.diff(ordered_probs))[0]
    threshold_indices = np.r_[distinct, len(ordered_probs) - 1]
    true_positives = np.cumsum(ordered_labels)[threshold_indices]
    false_positives = 1 + threshold_indices - true_positives
    precision = true_positives / (true_positives + false_positives)
    recall = true_positives / positives
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def brier_score(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
) -> float:
    """Return patient-level Brier score."""
    labels, probs = _validate_binary_inputs(y_true, y_prob)
    return float(np.mean((probs - labels) ** 2))


def negative_log_likelihood(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    eps: float = PROBABILITY_EPSILON,
) -> float:
    """Return binary negative log-likelihood with probabilities clipped to [eps, 1-eps]."""
    labels, probs = _validate_binary_inputs(y_true, y_prob)
    clipped = np.clip(probs, eps, 1.0 - eps)
    return float(
        -np.mean(labels * np.log(clipped) + (1 - labels) * np.log(1.0 - clipped))
    )


def expected_calibration_error(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    n_bins: int = 10,
) -> float:
    """Return expected calibration error (ECE) using equal-width bins on [0, 1]."""
    if int(n_bins) <= 0:
        raise ValueError("n_bins must be a positive integer")
    labels, probs = _validate_binary_inputs(y_true, y_prob)
    bins = int(n_bins)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n_total = len(labels)
    for idx in range(bins):
        left, right = edges[idx], edges[idx + 1]
        if idx == bins - 1:
            mask = (probs >= left) & (probs <= right)
        else:
            mask = (probs >= left) & (probs < right)
        if mask.any():
            ece += (float(mask.sum()) / n_total) * abs(
                float(probs[mask].mean()) - float(labels[mask].mean())
            )
    return float(ece)


def wilson_ci(
    successes: int,
    total: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Return two-sided Wilson score confidence interval (low, high) for a proportion."""
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly in (0, 1)")
    k = int(successes)
    n = int(total)
    if n <= 0:
        return float("nan"), float("nan")
    if k < 0 or k > n:
        raise ValueError(f"successes ({k}) must lie in [0, total={n}]")
    z = float(stats.norm.ppf(0.5 + confidence / 2.0))
    p_hat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def compute_binary_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute full patient-level discrimination, threshold, and probability metrics.

    Positive class is CE (1) and negative class is AE (0). Predictions are
    classified as CE when ``y_prob >= threshold`` (default ``0.5``).
    """
    labels, probs = _validate_binary_inputs(y_true, y_prob)
    predicted = (probs >= float(threshold)).astype(np.int64)

    tp = int(((predicted == 1) & (labels == 1)).sum())
    tn = int(((predicted == 0) & (labels == 0)).sum())
    fp = int(((predicted == 1) & (labels == 0)).sum())
    fn = int(((predicted == 0) & (labels == 1)).sum())

    n_total = int(len(labels))
    n_ce = int((labels == 1).sum())
    n_ae = int((labels == 0).sum())

    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    ppv = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else float("nan")
    accuracy = float((tp + tn) / n_total)
    f1_denom = 2 * tp + fp + fn
    f1 = float(2 * tp / f1_denom) if f1_denom > 0 else 0.0

    return {
        "n": n_total,
        "n_ae": n_ae,
        "n_ce": n_ce,
        "threshold": float(threshold),
        "auroc": compute_auroc(labels, probs),
        "auprc": compute_auprc(labels, probs),
        "accuracy": accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "brier": brier_score(labels, probs),
        "nll": negative_log_likelihood(labels, probs),
        "ece": expected_calibration_error(labels, probs, n_bins=n_bins),
    }


def per_fold_summary(
    fold_metrics: Sequence[Mapping[str, Any]],
    keys: Sequence[str] | None = None,
    confidence: float = 0.95,
) -> dict[str, dict[str, Any]]:
    """Summarize outer-fold metrics as per-fold mean +/- SD and 95% t-interval.

    Internal cross-validation results must be reported via per-fold mean +/- SD
    rather than pooled out-of-fold estimates.
    """
    if not fold_metrics:
        raise ValueError("fold_metrics must be non-empty")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie strictly in (0, 1)")

    if keys is None:
        excluded = {"n", "n_ae", "n_ce", "tp", "tn", "fp", "fn", "threshold", "fold", "fold_id"}
        selected_keys = [
            k
            for k, v in fold_metrics[0].items()
            if k not in excluded and isinstance(v, (int, float, np.floating, np.integer))
        ]
    else:
        selected_keys = list(keys)

    summary: dict[str, dict[str, Any]] = {}
    for key in selected_keys:
        raw_vals = [float(item[key]) for item in fold_metrics if key in item]
        finite_vals = np.asarray([v for v in raw_vals if np.isfinite(v)], dtype=np.float64)
        k_folds = int(len(finite_vals))
        if k_folds == 0:
            summary[key] = {
                "mean": float("nan"),
                "sd": float("nan"),
                "t_ci_low": float("nan"),
                "t_ci_high": float("nan"),
                "min": float("nan"),
                "max": float("nan"),
                "n_folds": 0,
                "values": raw_vals,
            }
            continue
        mean_val = float(np.mean(finite_vals))
        if k_folds > 1:
            sd_val = float(np.std(finite_vals, ddof=1))
            t_crit = float(stats.t.ppf(0.5 + confidence / 2.0, df=k_folds - 1))
            half_width = t_crit * sd_val / math.sqrt(k_folds)
            ci_low = mean_val - half_width
            ci_high = mean_val + half_width
        else:
            sd_val = 0.0
            ci_low = float("nan")
            ci_high = float("nan")
        summary[key] = {
            "mean": mean_val,
            "sd": sd_val,
            "t_ci_low": float(ci_low),
            "t_ci_high": float(ci_high),
            "min": float(np.min(finite_vals)),
            "max": float(np.max(finite_vals)),
            "n_folds": k_folds,
            "values": raw_vals,
        }
    return summary


def summarize_fold_predictions(
    patient_rows: Sequence[Mapping[str, Any]],
    *,
    prob_key: str = "ce_prob",
    label_key: str = "label",
    fold_key: str = "fold",
    threshold: float = DEFAULT_THRESHOLD,
    n_bins: int = 10,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compute outer-fold metrics and primary per-fold mean +/- SD summary."""
    if not patient_rows:
        raise ValueError("patient_rows must be non-empty")
    grouped: dict[int, list[Mapping[str, Any]]] = {}
    for row in patient_rows:
        fold_id = int(row[fold_key])
        grouped.setdefault(fold_id, []).append(row)

    per_fold: dict[str, dict[str, Any]] = {}
    fold_list: list[dict[str, Any]] = []
    for fold_id in sorted(grouped):
        rows = grouped[fold_id]
        y = [int(r[label_key]) for r in rows]
        p = [float(r[prob_key]) for r in rows]
        m = compute_binary_metrics(y, p, threshold=threshold, n_bins=n_bins)
        m["fold"] = fold_id
        per_fold[str(fold_id)] = m
        fold_list.append(m)

    return {
        "n_patients": len(patient_rows),
        "n_folds": len(fold_list),
        "threshold": float(threshold),
        "summary_method": "per_fold_mean_sd",
        "summary": per_fold_summary(fold_list, confidence=confidence),
        "per_fold": per_fold,
    }
