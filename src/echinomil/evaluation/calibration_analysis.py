"""Calibration diagnostics, exploratory logistic recalibration, and triage analysis.

Implements:
- Calibration-in-the-large (CITL, fixed slope beta = 1)
- Joint logistic calibration intercept and slope
- Exploratory in-sample full logistic recalibration
- Equal-width reliability diagram bins with Wilson 95% confidence intervals
- AE-prioritized threshold-referral trade-off sweep and >=90% AE-specificity cutoff
- Prediction-driven matched-specificity CE sensitivity benchmarks
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from echinomil.evaluation.metrics import (
    DEFAULT_THRESHOLD,
    PROBABILITY_EPSILON,
    _validate_binary_inputs,
    compute_binary_metrics,
    wilson_ci,
)


def _clipped_logit(probs: np.ndarray, eps: float = PROBABILITY_EPSILON) -> np.ndarray:
    clipped = np.clip(probs, eps, 1.0 - eps)
    return logit(clipped)


def _logistic_nll_and_grad_citl(alpha: np.ndarray, y: np.ndarray, lp: np.ndarray) -> tuple[float, np.ndarray]:
    eta = alpha[0] + lp
    nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
    grad = np.asarray([float(np.sum(expit(eta) - y))], dtype=np.float64)
    return nll, grad


def _logistic_nll_and_grad_joint(weights: np.ndarray, y: np.ndarray, lp: np.ndarray) -> tuple[float, np.ndarray]:
    eta = weights[0] + weights[1] * lp
    nll = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
    diff = expit(eta) - y
    grad = np.asarray([float(np.sum(diff)), float(np.sum(diff * lp))], dtype=np.float64)
    return nll, grad


def fit_calibration_in_the_large(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    eps: float = PROBABILITY_EPSILON,
) -> dict[str, Any]:
    """Fit calibration-in-the-large (CITL) intercept with logistic slope fixed to 1.

    Solves ``min_alpha NLL(y, sigmoid(alpha + logit(p)))``.
    """
    y, p = _validate_binary_inputs(y_true, y_prob)
    if len(np.unique(y)) < 2:
        return {
            "citl": float("nan"),
            "nll_before": float("nan"),
            "nll_after": float("nan"),
            "converged": False,
        }

    lp = _clipped_logit(p, eps=eps)
    nll_before = float(np.mean(np.logaddexp(0.0, lp) - y * lp))
    res = minimize(
        _logistic_nll_and_grad_citl,
        x0=np.asarray([0.0], dtype=np.float64),
        args=(y, lp),
        jac=True,
        method="BFGS",
    )
    citl = float(res.x[0])
    eta_after = citl + lp
    nll_after = float(np.mean(np.logaddexp(0.0, eta_after) - y * eta_after))
    return {
        "citl": citl,
        "nll_before": nll_before,
        "nll_after": nll_after,
        "converged": bool(res.success),
    }


def fit_logistic_calibration(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    eps: float = PROBABILITY_EPSILON,
) -> dict[str, Any]:
    """Fit joint logistic calibration intercept and slope on log-odds predictions.

    Solves ``min_{a, b} NLL(y, sigmoid(a + b * logit(p)))`` and also reports
    the fixed-slope CITL intercept.
    """
    y, p = _validate_binary_inputs(y_true, y_prob)
    if len(np.unique(y)) < 2:
        return {
            "citl": float("nan"),
            "intercept": float("nan"),
            "slope": float("nan"),
            "converged": False,
        }

    citl_res = fit_calibration_in_the_large(y, p, eps=eps)
    lp = _clipped_logit(p, eps=eps)
    res = minimize(
        _logistic_nll_and_grad_joint,
        x0=np.asarray([0.0, 1.0], dtype=np.float64),
        args=(y, lp),
        jac=True,
        method="BFGS",
    )
    if not np.isfinite(res.x).all():
        res = minimize(
            _logistic_nll_and_grad_joint,
            x0=np.asarray([0.0, 1.0], dtype=np.float64),
            args=(y, lp),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-25.0, 25.0), (-25.0, 25.0)],
        )
    intercept = float(res.x[0])
    slope = float(res.x[1])
    return {
        "citl": float(citl_res["citl"]),
        "intercept": intercept,
        "slope": slope,
        "converged": bool(res.success and citl_res["converged"]),
    }


def posthoc_logistic_recalibration(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    eps: float = PROBABILITY_EPSILON,
    n_bins: int = 10,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    """Perform exploratory in-sample full logistic recalibration.

    Fits ``p_recal = sigmoid(intercept + slope * logit(clip(p)))`` on the
    supplied cohort and returns recalibrated probabilities together with
    before/after discrimination and calibration metrics.
    """
    y, p = _validate_binary_inputs(y_true, y_prob)
    cal = fit_logistic_calibration(y, p, eps=eps)
    lp = _clipped_logit(p, eps=eps)
    if np.isfinite(cal["intercept"]) and np.isfinite(cal["slope"]):
        p_recal = np.asarray(expit(cal["intercept"] + cal["slope"] * lp), dtype=np.float64)
        p_recal = np.clip(p_recal, 0.0, 1.0)
    else:
        p_recal = p.copy()

    return {
        "citl": float(cal["citl"]),
        "intercept": float(cal["intercept"]),
        "slope": float(cal["slope"]),
        "converged": bool(cal["converged"]),
        "recalibrated_probs": p_recal,
        "metrics_before": compute_binary_metrics(y, p, threshold=threshold, n_bins=n_bins),
        "metrics_after": compute_binary_metrics(y, p_recal, threshold=threshold, n_bins=n_bins),
        "note": "Exploratory in-sample recalibration; not a locked deployment calibration.",
    }


def reliability_diagram_bins(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    n_bins: int = 10,
    confidence: float = 0.95,
    include_empty: bool = False,
) -> list[dict[str, Any]]:
    """Compute equal-width reliability diagram bins with Wilson score CIs."""
    if int(n_bins) <= 0:
        raise ValueError("n_bins must be a positive integer")
    y, p = _validate_binary_inputs(y_true, y_prob)
    bins = int(n_bins)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows: list[dict[str, Any]] = []
    for idx in range(bins):
        left = float(edges[idx])
        right = float(edges[idx + 1])
        if idx == bins - 1:
            mask = (p >= left) & (p <= right)
        else:
            mask = (p >= left) & (p < right)
        count = int(mask.sum())
        if count == 0:
            if include_empty:
                rows.append(
                    {
                        "bin": idx + 1,
                        "bin_left": left,
                        "bin_right": right,
                        "n": 0,
                        "n_positive": 0,
                        "mean_pred": float("nan"),
                        "observed_freq": float("nan"),
                        "wilson_low": float("nan"),
                        "wilson_high": float("nan"),
                    }
                )
            continue
        n_pos = int(y[mask].sum())
        lo, hi = wilson_ci(n_pos, count, confidence=confidence)
        rows.append(
            {
                "bin": idx + 1,
                "bin_left": left,
                "bin_right": right,
                "n": count,
                "n_positive": n_pos,
                "mean_pred": float(p[mask].mean()),
                "observed_freq": float(y[mask].mean()),
                "wilson_low": float(lo),
                "wilson_high": float(hi),
            }
        )
    return rows


def _operating_point_at_threshold(
    y: np.ndarray,
    p: np.ndarray,
    tau: float,
) -> dict[str, float]:
    n_ae = int((y == 0).sum())
    n_ce = int((y == 1).sum())
    pred_ce = p >= tau
    ae_spec = float(((~pred_ce) & (y == 0)).sum() / n_ae) if n_ae > 0 else float("nan")
    ce_sens = float((pred_ce & (y == 1)).sum() / n_ce) if n_ce > 0 else float("nan")
    referral = float((~pred_ce).mean())
    return {
        "threshold": float(tau),
        "ae_specificity": ae_spec,
        "ce_sensitivity": ce_sens,
        "predicted_ae_referral_rate": referral,
    }


def _find_matched_specificity_point(
    y: np.ndarray,
    p: np.ndarray,
    target_ae_specificity: float,
) -> dict[str, float]:
    """Select the exact decision threshold maximizing CE sensitivity at >= target AE specificity."""
    if not (0.0 <= target_ae_specificity <= 1.0):
        raise ValueError("target_ae_specificity must lie in [0, 1]")
    n_ae = int((y == 0).sum())
    n_ce = int((y == 1).sum())
    if n_ae == 0 or n_ce == 0:
        raise ValueError("Both AE (0) and CE (1) cases are required for specificity matching")

    unique_probs = np.sort(np.unique(p))
    best: tuple[float, float, float, float, float] | None = None
    for tau in unique_probs:
        pred_ce = p >= tau
        sp = float(((~pred_ce) & (y == 0)).sum() / n_ae)
        if sp >= target_ae_specificity - 1e-12:
            sn = float((pred_ce & (y == 1)).sum() / n_ce)
            rf = float((~pred_ce).mean())
            cand = (sn, sp, -float(tau), float(tau), rf)
            if best is None or cand > best:
                best = cand

    if best is None:
        fallback_tau = float(np.nextafter(float(np.max(p)), np.inf))
        pred_ce = p >= fallback_tau
        sp = float(((~pred_ce) & (y == 0)).sum() / n_ae)
        sn = float((pred_ce & (y == 1)).sum() / n_ce)
        rf = float((~pred_ce).mean())
        best = (sn, sp, -fallback_tau, fallback_tau, rf)

    sens, spec, _, tau_exact, ref = best
    return {
        "target_ae_specificity": float(target_ae_specificity),
        "threshold": float(tau_exact),
        "ae_specificity": float(spec),
        "ce_sensitivity": float(sens),
        "predicted_ae_referral_rate": float(ref),
    }


def threshold_referral_sweep(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    thresholds: Sequence[float] | np.ndarray | None = None,
    target_ae_specificity: float = 0.90,
) -> dict[str, Any]:
    """Compute AE-prioritized threshold-referral trade-off curves and ``tau_90``.

    Under the AE-prioritized triage convention, patients with ``p(CE) < tau``
    are referred as suspected AE. The sweep spans ``tau in [0.10, 0.90]`` by
    default and includes both ``0.50`` and the exact cutoff achieving at least
    ``target_ae_specificity`` (default ``0.90``).
    """
    y, p = _validate_binary_inputs(y_true, y_prob)
    target_point = _find_matched_specificity_point(y, p, target_ae_specificity)
    at_0_5 = _operating_point_at_threshold(y, p, DEFAULT_THRESHOLD)

    if thresholds is None:
        base_grid = np.linspace(0.10, 0.90, 161)
        extra = [DEFAULT_THRESHOLD]
        if 0.0 <= target_point["threshold"] <= 1.0:
            extra.append(target_point["threshold"])
        grid = np.unique(np.concatenate([base_grid, np.asarray(extra, dtype=np.float64)]))
    else:
        grid = np.sort(np.unique(np.asarray(thresholds, dtype=np.float64)))

    curve_rows = [_operating_point_at_threshold(y, p, float(t)) for t in grid]
    return {
        "n": int(len(y)),
        "n_ae": int((y == 0).sum()),
        "n_ce": int((y == 1).sum()),
        "thresholds": [row["threshold"] for row in curve_rows],
        "ae_specificity": [row["ae_specificity"] for row in curve_rows],
        "ce_sensitivity": [row["ce_sensitivity"] for row in curve_rows],
        "predicted_ae_referral_rate": [row["predicted_ae_referral_rate"] for row in curve_rows],
        "curve": curve_rows,
        "at_0_5": at_0_5,
        "at_target_specificity": target_point,
        "tau_target": float(target_point["threshold"]),
        "tau_90": float(target_point["threshold"]) if abs(target_ae_specificity - 0.90) < 1e-9 else float(
            _find_matched_specificity_point(y, p, 0.90)["threshold"]
        ),
    }


def matched_specificity_sensitivity(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    target_specificities: Sequence[float] = (0.80, 0.90),
) -> dict[str, dict[str, float]]:
    """Compute prediction-driven CE sensitivity at matched AE specificity levels.

    Directly evaluates ``(y_true, y_prob)`` without lookup tables or hardcoded
    operating points.
    """
    y, p = _validate_binary_inputs(y_true, y_prob)
    results: dict[str, dict[str, float]] = {}
    for target in target_specificities:
        t = float(target)
        pct = t * 100.0
        key = f"spec_{int(round(pct))}" if abs(pct - round(pct)) < 1e-6 else f"spec_{pct:.4g}"
        results[key] = _find_matched_specificity_point(y, p, t)
    return results
