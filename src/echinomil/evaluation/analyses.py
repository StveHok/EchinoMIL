"""Manuscript statistical and sensitivity analyses (Q1, Q2, Q3, and attention deletion).

All functions operate strictly on de-identified patient records and numerical
arrays with zero personally identifiable information.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy import stats

from echinomil.evaluation.metrics import (
    DEFAULT_THRESHOLD,
    brier_score,
    compute_auroc,
    compute_binary_metrics,
    per_fold_summary,
    wilson_ci,
)
from echinomil.evaluation.statistics import (
    delong_paired_test,
    paired_permutation_test,
    paired_stratified_bootstrap,
    stratified_bootstrap_ci,
)


ARCHIVE_SIZE_STRATA: tuple[tuple[str, int, int | None], ...] = (
    ("2-4", 2, 4),
    ("5-8", 5, 8),
    ("9-15", 9, 15),
    (">=16", 16, None),
)


def _archive_stratum_label(n_images: int) -> str:
    if n_images <= 1:
        return "1"
    for label, lo, hi in ARCHIVE_SIZE_STRATA:
        if n_images >= lo and (hi is None or n_images <= hi):
            return label
    return ">=16"


def _mean_ci95(values: Sequence[float]) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    mean_val = float(np.mean(arr))
    if len(arr) == 1:
        return mean_val, float("nan"), float("nan")
    se = float(np.std(arr, ddof=1) / math.sqrt(len(arr)))
    t_crit = float(stats.t.ppf(0.975, df=len(arr) - 1))
    return mean_val, float(mean_val - t_crit * se), float(mean_val + t_crit * se)


def _summarize_instability_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n_patients": 0,
            "any_flip_count": 0,
            "any_flip_rate": float("nan"),
            "any_flip_wilson_ci95": (float("nan"), float("nan")),
            "always_correct_count": 0,
            "always_correct_rate": float("nan"),
            "always_incorrect_count": 0,
            "always_incorrect_rate": float("nan"),
            "prob_range_mean": float("nan"),
            "prob_range_ci95": (float("nan"), float("nan")),
            "prob_range_ge_0_5_count": 0,
            "prob_range_ge_0_5_rate": float("nan"),
            "prob_range_ge_0_5_wilson_ci95": (float("nan"), float("nan")),
            "exhaustive_any_flip_count": 0,
            "exhaustive_any_flip_rate": float("nan"),
            "exhaustive_any_flip_wilson_ci95": (float("nan"), float("nan")),
            "exact_pairwise_disagreement_mean": float("nan"),
            "exact_pairwise_disagreement_median": float("nan"),
            "with_replacement_pairwise_disagreement_mean": float("nan"),
        }

    flip_cnt = sum(int(r["any_flip"]) for r in rows)
    always_ok = sum(r["stability_state"] == "always_correct" for r in rows)
    always_err = sum(r["stability_state"] == "always_incorrect" for r in rows)
    exh_flip_cnt = sum(int(r["exhaustive_any_flip"]) for r in rows)
    ge_half_cnt = sum(int(r["prob_range_ge_0_5"]) for r in rows)

    ranges = [float(r["prob_range"]) for r in rows]
    range_mean, range_lo, range_hi = _mean_ci95(ranges)
    exact_pair = [float(r["exact_pairwise_disagreement"]) for r in rows]
    wr_pair = [float(r["with_replacement_pairwise_disagreement"]) for r in rows]

    return {
        "n_patients": n,
        "any_flip_count": int(flip_cnt),
        "any_flip_rate": float(flip_cnt / n),
        "any_flip_wilson_ci95": wilson_ci(flip_cnt, n),
        "always_correct_count": int(always_ok),
        "always_correct_rate": float(always_ok / n),
        "always_incorrect_count": int(always_err),
        "always_incorrect_rate": float(always_err / n),
        "prob_range_mean": range_mean,
        "prob_range_ci95": (range_lo, range_hi),
        "prob_range_ge_0_5_count": int(ge_half_cnt),
        "prob_range_ge_0_5_rate": float(ge_half_cnt / n),
        "prob_range_ge_0_5_wilson_ci95": wilson_ci(ge_half_cnt, n),
        "exhaustive_any_flip_count": int(exh_flip_cnt),
        "exhaustive_any_flip_rate": float(exh_flip_cnt / n),
        "exhaustive_any_flip_wilson_ci95": wilson_ci(exh_flip_cnt, n),
        "exact_pairwise_disagreement_mean": float(np.mean(exact_pair)),
        "exact_pairwise_disagreement_median": float(np.median(exact_pair)),
        "with_replacement_pairwise_disagreement_mean": float(np.mean(wr_pair)),
    }


def analyze_single_image_instability(
    patient_records: Sequence[Mapping[str, Any]],
    *,
    n_draws: int = 100,
    threshold: float = DEFAULT_THRESHOLD,
    seed: int = 20260613,
) -> dict[str, Any]:
    """Quantify Q1 single-image selection sensitivity on de-identified patient records.

    Each element of ``patient_records`` must contain:
    - ``patient_id`` (str): de-identified patient identifier
    - ``label`` (int): 0 for AE, 1 for CE
    - ``frame_probs`` (Sequence[float]): uncalibrated single-image CE probabilities
    - ``fold`` (int, optional): outer CV fold index for deterministic ordering
    """
    if not patient_records:
        raise ValueError("patient_records must be non-empty")
    n_draws = int(n_draws)
    if n_draws <= 0:
        raise ValueError("n_draws must be positive")

    has_folds = all("fold" in r and r["fold"] is not None for r in patient_records)
    if has_folds:
        ordered = sorted(patient_records, key=lambda r: (int(r["fold"]), str(r["patient_id"])))
    else:
        ordered = sorted(patient_records, key=lambda r: str(r["patient_id"]))

    rng = np.random.default_rng(int(seed))
    patient_rows: list[dict[str, Any]] = []
    for rec in ordered:
        pid = str(rec["patient_id"])
        label = int(rec["label"])
        if label not in (0, 1):
            raise ValueError(f"Invalid label {label} for patient {pid}")
        probs = np.asarray(rec["frame_probs"], dtype=np.float64)
        if probs.ndim != 1 or len(probs) == 0:
            raise ValueError(f"frame_probs must be non-empty 1D array for patient {pid}")
        if not np.isfinite(probs).all() or ((probs < 0.0) | (probs > 1.0)).any():
            raise ValueError(f"frame_probs must lie in [0, 1] for patient {pid}")

        n_img = len(probs)
        selected = np.asarray([int(rng.permutation(n_img)[0]) for _ in range(n_draws)], dtype=np.int64)
        drawn_probs = probs[selected]
        drawn_pred = drawn_probs >= float(threshold)
        n_pred_ce = int(drawn_pred.sum())
        n_pred_ae = n_draws - n_pred_ce
        any_flip = 0 < n_pred_ce < n_draws
        n_correct = n_pred_ce if label == 1 else n_pred_ae
        if any_flip:
            state = "flipped"
        elif n_correct == n_draws:
            state = "always_correct"
        else:
            state = "always_incorrect"

        full_pred = probs >= float(threshold)
        k1 = int(full_pred.sum())
        k0 = n_img - k1
        exhaustive_any_flip = (k1 > 0) and (k0 > 0)
        exact_pairwise = float((2.0 * k1 * k0) / (n_img * (n_img - 1))) if n_img >= 2 else 0.0
        q_ce = n_pred_ce / float(n_draws)
        wr_pairwise = float(2.0 * q_ce * (1.0 - q_ce))

        prob_range = float(np.ptp(probs))
        draw_prob_sd = float(np.std(drawn_probs, ddof=1)) if n_draws > 1 else 0.0

        row: dict[str, Any] = {
            "patient_id": pid,
            "label": label,
            "n_images": int(n_img),
            "stratum": _archive_stratum_label(n_img),
            "any_flip": bool(any_flip),
            "stability_state": state,
            "n_pred_ce": n_pred_ce,
            "n_pred_ae": n_pred_ae,
            "n_correct": int(n_correct),
            "prob_min": float(np.min(probs)),
            "prob_max": float(np.max(probs)),
            "prob_range": prob_range,
            "prob_range_ge_0_5": bool(prob_range >= 0.5),
            "draw_prob_mean": float(np.mean(drawn_probs)),
            "draw_prob_sd": draw_prob_sd,
            "exhaustive_any_flip": bool(exhaustive_any_flip),
            "exact_pairwise_disagreement": exact_pairwise,
            "with_replacement_pairwise_disagreement": wr_pairwise,
        }
        if has_folds:
            row["fold"] = int(rec["fold"])
        patient_rows.append(row)

    overall = _summarize_instability_subset(patient_rows)
    by_label = {
        "AE": _summarize_instability_subset([r for r in patient_rows if r["label"] == 0]),
        "CE": _summarize_instability_subset([r for r in patient_rows if r["label"] == 1]),
    }
    by_stratum = {
        stratum_name: _summarize_instability_subset(
            [r for r in patient_rows if r["stratum"] == stratum_name]
        )
        for stratum_name, _, _ in ARCHIVE_SIZE_STRATA
    }
    if any(r["stratum"] == "1" for r in patient_rows):
        by_stratum["1"] = _summarize_instability_subset(
            [r for r in patient_rows if r["stratum"] == "1"]
        )

    return {
        "threshold": float(threshold),
        "n_draws": n_draws,
        "seed": int(seed),
        "overall": overall,
        "by_label": by_label,
        "by_archive_size_stratum": by_stratum,
        "patient_summaries": patient_rows,
    }


def select_deterministic_single_image_index(image_keys: Sequence[str]) -> int:
    """Select the label-blind deterministic single image at ``(N - 1) // 2`` in lexicographical order.

    Returns the index within the original ``image_keys`` sequence.
    """
    if not image_keys:
        raise ValueError("image_keys must be non-empty")
    indexed = sorted(enumerate(str(k) for k in image_keys), key=lambda pair: (pair[1], pair[0]))
    median_pos = (len(indexed) - 1) // 2
    return int(indexed[median_pos][0])


def _unpack_score(score_result: Any) -> tuple[float, float]:
    if isinstance(score_result, tuple) and len(score_result) >= 2:
        return float(score_result[0]), float(score_result[1])
    val = float(score_result)
    return val, val


def _stratified_resample_indices(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    chunks = []
    for cls in (0, 1):
        idx = np.flatnonzero(labels == cls)
        if len(idx) == 0:
            raise ValueError("Both AE and CE classes are required for stratified resampling")
        chunks.append(idx[rng.integers(0, len(idx), size=len(idx))])
    return np.concatenate(chunks)


def _evaluate_draw_matrix(
    labels: np.ndarray,
    folds: np.ndarray | None,
    raw_draws: np.ndarray,
    scaled_draws: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Summarize (n_patients, n_draws) prediction matrices across draws."""
    n_draws = raw_draws.shape[1]
    aucs: list[float] = []
    accs: list[float] = []
    briers: list[float] = []
    for d in range(n_draws):
        if folds is None:
            aucs.append(compute_auroc(labels, raw_draws[:, d]))
            accs.append(float(((scaled_draws[:, d] >= threshold) == labels).mean()))
            briers.append(brier_score(labels, scaled_draws[:, d]))
        else:
            f_auc, f_acc, f_br = [], [], []
            for fold_id in np.unique(folds):
                m = folds == fold_id
                f_auc.append(compute_auroc(labels[m], raw_draws[m, d]))
                f_acc.append(float(((scaled_draws[m, d] >= threshold) == labels[m]).mean()))
                f_br.append(brier_score(labels[m], scaled_draws[m, d]))
            aucs.append(float(np.mean(f_auc)))
            accs.append(float(np.mean(f_acc)))
            briers.append(float(np.mean(f_br)))
    ddof = 1 if n_draws > 1 else 0
    return {
        "auroc_mean": float(np.mean(aucs)),
        "auroc_sd_across_draws": float(np.std(aucs, ddof=ddof)),
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_sd_across_draws": float(np.std(accs, ddof=ddof)),
        "brier_mean": float(np.mean(briers)),
        "brier_sd_across_draws": float(np.std(briers, ddof=ddof)),
    }


def _nested_all_minus_subset_bootstrap(
    labels: np.ndarray,
    folds: np.ndarray | None,
    all_raw: np.ndarray,
    subset_raw_draws: np.ndarray,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    n_draws = subset_raw_draws.shape[1]
    rng = np.random.default_rng(int(seed))
    diffs: list[float] = []
    if folds is None:
        all_auc = compute_auroc(labels, all_raw)
        sub_auc = float(np.mean([compute_auroc(labels, subset_raw_draws[:, d]) for d in range(n_draws)]))
        for _ in range(n_boot):
            idx = _stratified_resample_indices(labels, rng)
            draw_idx = rng.integers(0, n_draws, size=len(idx))
            y_b = labels[idx]
            a_b = all_raw[idx]
            s_b = subset_raw_draws[idx, draw_idx]
            da = compute_auroc(y_b, a_b) - compute_auroc(y_b, s_b)
            if np.isfinite(da):
                diffs.append(float(da))
    else:
        unique_folds = np.unique(folds)
        all_auc = float(np.mean([compute_auroc(labels[folds == f], all_raw[folds == f]) for f in unique_folds]))
        sub_auc = float(
            np.mean(
                [
                    np.mean([compute_auroc(labels[folds == f], subset_raw_draws[folds == f, d]) for f in unique_folds])
                    for d in range(n_draws)
                ]
            )
        )
        fold_indices = [np.flatnonzero(folds == f) for f in unique_folds]
        for _ in range(n_boot):
            f_diffs = []
            valid = True
            for f_idx in fold_indices:
                local = _stratified_resample_indices(labels[f_idx], rng)
                chosen = f_idx[local]
                draw_idx = rng.integers(0, n_draws, size=len(chosen))
                da = compute_auroc(labels[chosen], all_raw[chosen]) - compute_auroc(
                    labels[chosen], subset_raw_draws[chosen, draw_idx]
                )
                if not np.isfinite(da):
                    valid = False
                    break
                f_diffs.append(float(da))
            if valid:
                diffs.append(float(np.mean(f_diffs)))
    ci_low, ci_high = (
        (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))
        if diffs
        else (float("nan"), float("nan"))
    )
    return {
        "all_minus_subset_auroc": float(all_auc - sub_auc),
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "n_boot": int(n_boot),
        "n_success": len(diffs),
    }


def analyze_image_budget_curve(
    patient_bags: Sequence[Mapping[str, Any]],
    score_bag_fn: Callable[[Any, int | None], Any],
    *,
    budgets: Sequence[int] = (1, 2, 3, 5, 8, 16),
    exact_k_budgets: Sequence[int] = (2, 3, 5, 8, 16),
    n_draws: int = 100,
    n_boot: int = 2000,
    threshold: float = DEFAULT_THRESHOLD,
    seed: int = 20260613,
) -> dict[str, Any]:
    """Run Q2 fixed-weight multi-image vs single-image and exact-k budget analyses.

    Parameters
    ----------
    patient_bags:
        De-identified patient bag dicts with keys ``patient_id``, ``label`` (0/1),
        ``features`` (indexable sequence/array/tensor of length ``N``), optional
        ``fold`` (int), and optional ``image_keys`` (Sequence[str] of length ``N``).
    score_bag_fn:
        Callable ``(subset_features, fold) -> (raw_ce_prob, calibrated_ce_prob)``
        or ``float`` probability using frozen Stage-2 weights.
    """
    if not patient_bags:
        raise ValueError("patient_bags must be non-empty")
    n_draws = int(n_draws)
    if n_draws <= 0:
        raise ValueError("n_draws must be positive")

    has_folds = all("fold" in b and b["fold"] is not None for b in patient_bags)
    if has_folds:
        ordered = sorted(patient_bags, key=lambda b: (int(b["fold"]), str(b["patient_id"])))
    else:
        ordered = sorted(patient_bags, key=lambda b: str(b["patient_id"]))

    n_patients = len(ordered)
    labels = np.asarray([int(b["label"]) for b in ordered], dtype=np.int64)
    folds = np.asarray([int(b["fold"]) for b in ordered], dtype=np.int64) if has_folds else None
    n_images = np.asarray([len(b["features"]) for b in ordered], dtype=np.int64)

    all_raw = np.empty(n_patients, dtype=np.float64)
    all_scaled = np.empty(n_patients, dtype=np.float64)
    det_raw = np.empty(n_patients, dtype=np.float64)
    det_scaled = np.empty(n_patients, dtype=np.float64)

    budget_list = sorted({int(k) for k in budgets if int(k) >= 1})
    exact_list = sorted({int(k) for k in exact_k_budgets if int(k) >= 1})
    all_k_needed = sorted(set(budget_list) | set(exact_list))

    draw_raw = {k: np.empty((n_patients, n_draws), dtype=np.float64) for k in all_k_needed}
    draw_scaled = {k: np.empty((n_patients, n_draws), dtype=np.float64) for k in all_k_needed}

    rng = np.random.default_rng(int(seed))
    for i, bag in enumerate(ordered):
        feats = bag["features"]
        fold_val = int(bag["fold"]) if has_folds else None
        n_img = len(feats)
        if n_img == 0:
            raise ValueError(f"Empty feature bag for patient {bag['patient_id']}")

        all_raw[i], all_scaled[i] = _unpack_score(score_bag_fn(feats, fold_val))

        keys = bag.get("image_keys") or [f"{j:06d}" for j in range(n_img)]
        det_idx = select_deterministic_single_image_index(keys)
        det_raw[i], det_scaled[i] = _unpack_score(score_bag_fn(feats[det_idx : det_idx + 1], fold_val))

        for d in range(n_draws):
            perm = rng.permutation(n_img)
            for k in all_k_needed:
                take = perm[: min(k, n_img)]
                raw_p, cal_p = _unpack_score(score_bag_fn(feats[take], fold_val))
                draw_raw[k][i, d] = raw_p
                draw_scaled[k][i, d] = cal_p

    if folds is None:
        all_summary: dict[str, Any] = compute_binary_metrics(labels, all_scaled, threshold=threshold)
        all_summary["auroc_raw"] = compute_auroc(labels, all_raw)
        det_summary: dict[str, Any] = compute_binary_metrics(labels, det_scaled, threshold=threshold)
        det_summary["auroc_raw"] = compute_auroc(labels, det_raw)
    else:
        fold_all_metrics = [
            compute_binary_metrics(labels[folds == f], all_scaled[folds == f], threshold=threshold)
            for f in np.unique(folds)
        ]
        fold_det_metrics = [
            compute_binary_metrics(labels[folds == f], det_scaled[folds == f], threshold=threshold)
            for f in np.unique(folds)
        ]
        all_summary = per_fold_summary(fold_all_metrics)
        det_summary = per_fold_summary(fold_det_metrics)

    det_paired_boot = paired_stratified_bootstrap(
        labels, all_raw, det_raw, metric="auroc", n_boot=n_boot, seed=seed + 11, folds=folds
    )
    if folds is None and int((labels == 1).sum()) >= 2 and int((labels == 0).sum()) >= 2:
        det_paired_test: dict[str, Any] = delong_paired_test(labels, all_raw, det_raw)
    else:
        det_paired_test = paired_permutation_test(
            labels, all_raw, det_raw, metric="auroc", n_perm=min(n_boot, 2000), seed=seed + 13, folds=folds
        )

    max_k_results: dict[str, Any] = {}
    for k in budget_list:
        stats_k = _evaluate_draw_matrix(labels, folds, draw_raw[k], draw_scaled[k], threshold)
        paired_k = _nested_all_minus_subset_bootstrap(
            labels, folds, all_raw, draw_raw[k], n_boot=n_boot, seed=seed + 100 + k
        )
        max_k_results[str(k)] = {**stats_k, **paired_k}

    exact_k_results: dict[str, Any] = {}
    for k in exact_list:
        eligible = n_images >= k
        n_elig = int(eligible.sum())
        if n_elig == 0 or len(np.unique(labels[eligible])) < 2:
            exact_k_results[str(k)] = {
                "n_eligible_patients": n_elig,
                "estimable": False,
            }
            continue
        elig_labels = labels[eligible]
        elig_folds = folds[eligible] if folds is not None else None
        if elig_folds is not None:
            valid_folds = all(len(np.unique(elig_labels[elig_folds == f])) == 2 for f in np.unique(elig_folds))
            if not valid_folds:
                elig_folds = None
        sub_stats = _evaluate_draw_matrix(
            elig_labels, elig_folds, draw_raw[k][eligible], draw_scaled[k][eligible], threshold
        )
        if elig_folds is None:
            all_on_elig_auroc = compute_auroc(elig_labels, all_raw[eligible])
            all_on_elig_brier = brier_score(elig_labels, all_scaled[eligible])
        else:
            all_on_elig_auroc = float(
                np.mean([compute_auroc(elig_labels[elig_folds == f], all_raw[eligible][elig_folds == f]) for f in np.unique(elig_folds)])
            )
            all_on_elig_brier = float(
                np.mean([brier_score(elig_labels[elig_folds == f], all_scaled[eligible][elig_folds == f]) for f in np.unique(elig_folds)])
            )
        exact_k_results[str(k)] = {
            "n_eligible_patients": n_elig,
            "n_ae": int((elig_labels == 0).sum()),
            "n_ce": int((elig_labels == 1).sum()),
            "estimable": True,
            "fold_stratified": elig_folds is not None,
            "exact_k": sub_stats,
            "all_images_on_eligible": {
                "auroc": float(all_on_elig_auroc),
                "brier": float(all_on_elig_brier),
            },
            "all_minus_exact_k_auroc": float(all_on_elig_auroc - sub_stats["auroc_mean"]),
        }

    return {
        "n_patients": n_patients,
        "n_draws": n_draws,
        "threshold": float(threshold),
        "fold_stratified": folds is not None,
        "all_images": all_summary,
        "deterministic_single_image": {
            "metrics": det_summary,
            "all_minus_single_bootstrap": det_paired_boot,
            "all_minus_single_test": det_paired_test,
        },
        "max_k": max_k_results,
        "exact_k": exact_k_results,
    }


def _extract_prob(row: Mapping[str, Any]) -> float:
    for key in ("ce_prob", "ensemble_ce_probability", "probability"):
        if key in row and row[key] is not None:
            return float(row[key])
    raise KeyError("Row must contain 'ce_prob', 'ensemble_ce_probability', or 'probability'")


def _extract_label(row: Mapping[str, Any]) -> int:
    for key in ("label", "label_numeric"):
        if key in row and row[key] is not None:
            return int(row[key])
    raise KeyError("Row must contain 'label' or 'label_numeric'")


def _evaluate_cohort_slice(
    rows: Sequence[Mapping[str, Any]],
    *,
    threshold: float,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    y = np.asarray([_extract_label(r) for r in rows], dtype=np.int64)
    p = np.asarray([_extract_prob(r) for r in rows], dtype=np.float64)
    point = compute_binary_metrics(y, p, threshold=threshold)
    wilson = {
        "sensitivity": wilson_ci(point["tp"], point["tp"] + point["fn"]),
        "specificity": wilson_ci(point["tn"], point["tn"] + point["fp"]),
        "ppv": wilson_ci(point["tp"], point["tp"] + point["fp"]),
        "npv": wilson_ci(point["tn"], point["tn"] + point["fn"]),
    }
    boot: dict[str, Any] = {}
    if int((y == 0).sum()) > 0 and int((y == 1).sum()) > 0:
        for idx, metric_name in enumerate(("auroc", "auprc", "accuracy", "sensitivity", "specificity", "f1", "brier", "nll", "ece")):
            boot[metric_name] = stratified_bootstrap_ci(
                y, p, metric=metric_name, n_boot=n_boot, seed=seed + idx, threshold=threshold
            )
    return {
        "point": point,
        "wilson_ci95": wilson,
        "bootstrap_ci95": boot,
    }


def analyze_external_cohorts(
    static_rows: Sequence[Mapping[str, Any]],
    video_rows: Sequence[Mapping[str, Any]] | None = None,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    video_budgets: Sequence[str] = ("k1", "k2", "k4", "k8", "k16"),
    primary_video_budget: str = "k8",
    subgroup_col: str | None = None,
    n_boot: int = 2000,
    seed: int = 44,
) -> dict[str, Any]:
    """Run Q3 external static, subgroup, video-budget, and paired static-vs-video analyses."""
    if not static_rows:
        raise ValueError("static_rows must be non-empty")

    output: dict[str, Any] = {
        "threshold": float(threshold),
        "n_boot": int(n_boot),
        "static_full": _evaluate_cohort_slice(static_rows, threshold=threshold, n_boot=n_boot, seed=seed),
    }

    n_img_key = next((k for k in ("n_images", "n_frames") if all(k in r for r in static_rows)), None)
    if n_img_key is not None:
        single_rows = [r for r in static_rows if int(r[n_img_key]) == 1]
        multi_rows = [r for r in static_rows if int(r[n_img_key]) >= 2]
        if single_rows:
            output["static_single_image"] = _evaluate_cohort_slice(
                single_rows, threshold=threshold, n_boot=n_boot, seed=seed + 100
            )
        if multi_rows:
            output["static_multi_image"] = _evaluate_cohort_slice(
                multi_rows, threshold=threshold, n_boot=n_boot, seed=seed + 200
            )

    if subgroup_col is not None:
        subgroups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for row in static_rows:
            if subgroup_col in row and row[subgroup_col] is not None and str(row[subgroup_col]) != "":
                subgroups[str(row[subgroup_col])].append(row)
        output["static_subgroups"] = {
            name: _evaluate_cohort_slice(group_rows, threshold=threshold, n_boot=n_boot, seed=seed + 300 + idx * 20)
            for idx, (name, group_rows) in enumerate(sorted(subgroups.items()))
        }

    if video_rows:
        by_budget: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for row in video_rows:
            by_budget[str(row.get("budget", primary_video_budget))].append(row)

        budget_results: dict[str, Any] = {}
        for idx, bud in enumerate(video_budgets):
            if bud in by_budget:
                budget_results[bud] = _evaluate_cohort_slice(
                    by_budget[bud], threshold=threshold, n_boot=n_boot, seed=seed + 500 + idx * 20
                )
        for bud in sorted(by_budget):
            if bud not in budget_results:
                budget_results[bud] = _evaluate_cohort_slice(
                    by_budget[bud], threshold=threshold, n_boot=n_boot, seed=seed + 700
                )
        output["video_budgets"] = budget_results

        # Paired video primary budget vs 1-frame budget
        if "k1" in by_budget and primary_video_budget in by_budget:
            v1_map = {str(r["patient_id"]): r for r in by_budget["k1"]}
            vp_map = {str(r["patient_id"]): r for r in by_budget[primary_video_budget]}
            shared = sorted(set(v1_map) & set(vp_map))
            if shared:
                y_v = np.asarray([_extract_label(vp_map[pid]) for pid in shared], dtype=np.int64)
                p_primary = np.asarray([_extract_prob(vp_map[pid]) for pid in shared], dtype=np.float64)
                p_k1 = np.asarray([_extract_prob(v1_map[pid]) for pid in shared], dtype=np.float64)
                output["paired_video_primary_vs_k1"] = {
                    "n_paired": len(shared),
                    "primary_budget": primary_video_budget,
                    "delong": delong_paired_test(y_v, p_primary, p_k1)
                    if int((y_v == 1).sum()) >= 2 and int((y_v == 0).sum()) >= 2
                    else None,
                    "bootstrap_auroc": paired_stratified_bootstrap(
                        y_v, p_primary, p_k1, metric="auroc", n_boot=n_boot, seed=seed + 800
                    ),
                }

        # Paired static vs primary video budget
        if primary_video_budget in by_budget:
            static_map = {str(r["patient_id"]): r for r in static_rows}
            video_map = {str(r["patient_id"]): r for r in by_budget[primary_video_budget]}
            shared = sorted(set(static_map) & set(video_map))
            if shared:
                y_pair = np.asarray([_extract_label(static_map[pid]) for pid in shared], dtype=np.int64)
                p_static = np.asarray([_extract_prob(static_map[pid]) for pid in shared], dtype=np.float64)
                p_video = np.asarray([_extract_prob(video_map[pid]) for pid in shared], dtype=np.float64)
                paired_metrics = {
                    metric_name: paired_stratified_bootstrap(
                        y_pair,
                        p_video,
                        p_static,
                        metric=metric_name,
                        n_boot=n_boot,
                        seed=seed + 900 + idx,
                        threshold=threshold,
                    )
                    for idx, metric_name in enumerate(("auroc", "accuracy", "sensitivity", "specificity", "brier"))
                }
                output["paired_video_vs_static"] = {
                    "n_paired": len(shared),
                    "video_budget": primary_video_budget,
                    "static_metrics": compute_binary_metrics(y_pair, p_static, threshold=threshold),
                    "video_metrics": compute_binary_metrics(y_pair, p_video, threshold=threshold),
                    "delong_video_minus_static": delong_paired_test(y_pair, p_video, p_static)
                    if int((y_pair == 1).sum()) >= 2 and int((y_pair == 0).sum()) >= 2
                    else None,
                    "bootstrap_video_minus_static": paired_metrics,
                }

    return output


def analyze_attention_deletion(
    patient_bags: Sequence[Mapping[str, Any]],
    score_with_attention_fn: Callable[[Any, int | None], tuple[float, np.ndarray]],
    *,
    n_random: int = 100,
    n_boot: int = 2000,
    seed: int = 20260613,
) -> dict[str, Any]:
    """Compare absolute CE probability shift after deleting top-attention vs random image.

    For each patient with ``N >= 2`` instances, deletes the highest-attention
    instance and compares ``|p_full - p_without_top|`` against the mean
    absolute probability shift across ``n_random`` single-image random
    deletions.
    """
    if not patient_bags:
        raise ValueError("patient_bags must be non-empty")
    n_random = int(n_random)
    n_boot = int(n_boot)
    if n_random <= 0 or n_boot <= 0:
        raise ValueError("n_random and n_boot must be positive")

    has_folds = all("fold" in b and b["fold"] is not None for b in patient_bags)
    if has_folds:
        ordered = sorted(patient_bags, key=lambda b: (int(b["fold"]), str(b["patient_id"])))
    else:
        ordered = sorted(patient_bags, key=lambda b: str(b["patient_id"]))

    records: list[dict[str, Any]] = []
    skipped_single = 0
    for idx_p, bag in enumerate(ordered):
        feats = bag["features"]
        n_img = len(feats)
        if n_img < 2:
            skipped_single += 1
            continue
        fold_val = int(bag["fold"]) if has_folds else None
        full_prob, weights = score_with_attention_fn(feats, fold_val)
        full_prob = float(full_prob)
        w = np.asarray(weights, dtype=np.float64)
        if w.ndim != 1 or len(w) != n_img:
            raise ValueError(f"Attention weights shape {w.shape} does not match bag size {n_img}")

        top_idx = int(np.argmax(w))
        keep_top = np.asarray([j for j in range(n_img) if j != top_idx], dtype=np.int64)
        without_top_prob, _ = score_with_attention_fn(feats[keep_top], fold_val)
        top_change = abs(full_prob - float(without_top_prob))

        local_rng = np.random.default_rng([int(seed), idx_p, n_img])
        rand_changes = np.empty(n_random, dtype=np.float64)
        for r_idx in range(n_random):
            rm = int(local_rng.integers(0, n_img))
            keep_rm = np.asarray([j for j in range(n_img) if j != rm], dtype=np.int64)
            cand_prob, _ = score_with_attention_fn(feats[keep_rm], fold_val)
            rand_changes[r_idx] = abs(full_prob - float(cand_prob))
        rand_mean = float(np.mean(rand_changes))

        row: dict[str, Any] = {
            "patient_id": str(bag["patient_id"]),
            "label": int(bag["label"]),
            "n_images": int(n_img),
            "top_attention_index": top_idx,
            "top_attention_weight": float(w[top_idx]),
            "top_attention_abs_change": float(top_change),
            "random_deletion_mean_abs_change": rand_mean,
            "excess_abs_change": float(top_change - rand_mean),
        }
        if has_folds:
            row["fold"] = fold_val
        records.append(row)

    if not records:
        return {
            "n_patients_multi_image": 0,
            "n_skipped_single_image": int(skipped_single),
            "top_mean_abs_change": float("nan"),
            "top_median_abs_change": float("nan"),
            "random_mean_abs_change": float("nan"),
            "random_median_abs_change": float("nan"),
            "mean_excess_abs_change": float("nan"),
            "excess_ci95": (float("nan"), float("nan")),
            "patient_rows": [],
        }

    top_arr = np.asarray([r["top_attention_abs_change"] for r in records], dtype=np.float64)
    rand_arr = np.asarray([r["random_deletion_mean_abs_change"] for r in records], dtype=np.float64)
    excess_arr = np.asarray([r["excess_abs_change"] for r in records], dtype=np.float64)

    boot_rng = np.random.default_rng(int(seed) + 1)
    boot_means = np.empty(n_boot, dtype=np.float64)
    n_rec = len(excess_arr)
    for b in range(n_boot):
        boot_means[b] = float(excess_arr[boot_rng.integers(0, n_rec, size=n_rec)].mean())
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    return {
        "n_patients_multi_image": n_rec,
        "n_skipped_single_image": int(skipped_single),
        "n_random_deletions": n_random,
        "n_boot": n_boot,
        "top_mean_abs_change": float(top_arr.mean()),
        "top_median_abs_change": float(np.median(top_arr)),
        "random_mean_abs_change": float(rand_arr.mean()),
        "random_median_abs_change": float(np.median(rand_arr)),
        "mean_excess_abs_change": float(excess_arr.mean()),
        "excess_ci95": (float(ci_low), float(ci_high)),
        "patient_rows": records,
    }
