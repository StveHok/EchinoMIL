#!/usr/bin/env python3
"""Run EchinoMIL statistical, calibration/triage, and Q1/Q2/Q3 sensitivity analyses."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

from echinomil.calibration.temperature import DEFAULT_THRESHOLD, load_temperatures, softmax_with_temperature
from echinomil.evaluation.analyses import (
    analyze_attention_deletion,
    analyze_external_cohorts,
    analyze_image_budget_curve,
    analyze_single_image_instability,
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
    compute_binary_metrics,
    summarize_fold_predictions,
)
from echinomil.evaluation.statistics import (
    delong_paired_test,
    paired_permutation_test,
    paired_stratified_bootstrap,
    stratified_bootstrap_ci,
)
from echinomil.models.checkpoint import load_aggregator_checkpoint
from echinomil.training.stage2_aggregator import load_feature_bags
from echinomil.utils import ensure_dir, get_device, parse_label, save_json


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _prob_col(row: Dict[str, Any], preferred: str | None = None) -> str:
    if preferred and preferred in row:
        return preferred
    for cand in ("prob_ce", "ce_prob", "ensemble_ce_probability", "prob_ce_raw", "probability"):
        if cand in row and str(row[cand]).strip() != "":
            return cand
    raise KeyError(f"Could not locate probability column in {list(row.keys())}")


def _load_patient_rows(path: Path, prob_col: str | None = None) -> List[Dict[str, Any]]:
    raw = _read_csv(path)
    if not raw:
        raise ValueError(f"Empty predictions CSV: {path}")
    pcol = _prob_col(raw[0], preferred=prob_col)
    rows: List[Dict[str, Any]] = []
    for r in raw:
        item = dict(r)
        item["patient_id"] = str(r["patient_id"]).strip()
        item["label"] = parse_label(r["label"])
        item["ce_prob"] = float(r[pcol])
        if "fold" in r and str(r["fold"]).strip().lstrip("-").isdigit():
            item["fold"] = int(r["fold"])
        elif "fold_id" in r and str(r["fold_id"]).strip().lstrip("-").isdigit():
            item["fold"] = int(r["fold_id"])
        if "n_images" in r and str(r["n_images"]).strip().isdigit():
            item["n_images"] = int(r["n_images"])
        elif "n_frames" in r and str(r["n_frames"]).strip().isdigit():
            item["n_images"] = int(r["n_frames"])
        rows.append(item)
    return rows


def _run_summary_and_calibration(
    pred_csv: Path,
    *,
    prob_col: str | None,
    threshold: float,
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    rows = _load_patient_rows(pred_csv, prob_col=prob_col)
    y = np.asarray([r["label"] for r in rows], dtype=np.int64)
    p = np.asarray([r["ce_prob"] for r in rows], dtype=np.float64)

    result: Dict[str, Any] = {
        "n_patients": len(rows),
        "threshold": float(threshold),
    }
    has_folds = all("fold" in r and r["fold"] >= 0 for r in rows) and len({r["fold"] for r in rows}) >= 2
    if has_folds:
        result["per_fold_summary"] = summarize_fold_predictions(
            rows, prob_key="ce_prob", label_key="label", fold_key="fold", threshold=threshold
        )
    else:
        result["binary_metrics"] = compute_binary_metrics(y, p, threshold=threshold)
        if int((y == 0).sum()) > 0 and int((y == 1).sum()) > 0:
            result["bootstrap_ci95"] = {
                m: stratified_bootstrap_ci(y, p, metric=m, n_boot=n_boot, seed=seed + idx, threshold=threshold)
                for idx, m in enumerate(("auroc", "auprc", "accuracy", "sensitivity", "specificity", "f1", "brier", "ece"))
            }

    result["calibration"] = {
        "citl": fit_calibration_in_the_large(y, p),
        "logistic": fit_logistic_calibration(y, p),
        "posthoc_recalibration": posthoc_logistic_recalibration(y, p, threshold=threshold),
        "reliability_bins": reliability_diagram_bins(y, p),
    }
    result["triage"] = {
        "threshold_referral_sweep": threshold_referral_sweep(y, p),
        "matched_specificity": matched_specificity_sensitivity(y, p, target_specificities=(0.80, 0.90)),
    }
    return result


def _run_compare(
    pred_a_csv: Path,
    pred_b_csv: Path,
    *,
    prob_col: str | None,
    threshold: float,
    n_boot: int,
    n_perm: int,
    seed: int,
) -> Dict[str, Any]:
    rows_a = {r["patient_id"]: r for r in _load_patient_rows(pred_a_csv, prob_col=prob_col)}
    rows_b = {r["patient_id"]: r for r in _load_patient_rows(pred_b_csv, prob_col=prob_col)}
    shared = sorted(set(rows_a) & set(rows_b))
    if not shared:
        raise ValueError("No overlapping patient_id entries between predictions A and B.")

    y = np.asarray([rows_a[pid]["label"] for pid in shared], dtype=np.int64)
    pa = np.asarray([rows_a[pid]["ce_prob"] for pid in shared], dtype=np.float64)
    pb = np.asarray([rows_b[pid]["ce_prob"] for pid in shared], dtype=np.float64)
    has_folds = all("fold" in rows_a[pid] and rows_a[pid]["fold"] >= 0 for pid in shared)
    folds = np.asarray([rows_a[pid]["fold"] for pid in shared], dtype=np.int64) if has_folds else None

    out: Dict[str, Any] = {
        "n_paired": len(shared),
        "metrics_a": compute_binary_metrics(y, pa, threshold=threshold),
        "metrics_b": compute_binary_metrics(y, pb, threshold=threshold),
        "paired_bootstrap_auroc": paired_stratified_bootstrap(
            y, pa, pb, metric="auroc", n_boot=n_boot, seed=seed, folds=folds, threshold=threshold
        ),
        "paired_permutation_auroc": paired_permutation_test(
            y, pa, pb, metric="auroc", n_perm=n_perm, seed=seed + 1, folds=folds, threshold=threshold
        ),
    }
    if int((y == 1).sum()) >= 2 and int((y == 0).sum()) >= 2:
        out["delong_paired"] = delong_paired_test(y, pa, pb)
    return out


def _run_q1(image_preds_csv: Path, *, threshold: float, n_draws: int, seed: int) -> Dict[str, Any]:
    raw = _read_csv(image_preds_csv)
    if not raw:
        raise ValueError(f"Empty image predictions CSV: {image_preds_csv}")
    pcol = _prob_col(raw[0])

    grouped: Dict[str, Dict[str, Any]] = {}
    for row in raw:
        if "split" in row and str(row["split"]).strip().lower() not in {"", "test"}:
            continue
        pid = str(row["patient_id"]).strip()
        rec = grouped.setdefault(
            pid,
            {
                "patient_id": pid,
                "label": parse_label(row["label"]),
                "frame_probs": [],
                "fold": int(row["fold"]) if "fold" in row and str(row["fold"]).strip().lstrip("-").isdigit() else None,
            },
        )
        rec["frame_probs"].append(float(row[pcol]))

    records = [grouped[pid] for pid in sorted(grouped)]
    return analyze_single_image_instability(records, n_draws=n_draws, threshold=threshold, seed=seed)


def _load_oof_feature_bags_and_models(
    feature_dir: Path,
    aggregator_dir: Path,
    temperatures_json: Path | None,
    device: torch.device,
) -> tuple[List[Dict[str, Any]], Dict[int, torch.nn.Module], Dict[int, float]]:
    fold_ids = sorted(
        int(p.name.split("_")[-1])
        for p in feature_dir.iterdir()
        if p.is_dir() and p.name.startswith("fold_") and p.name.split("_")[-1].isdigit()
    )
    if not fold_ids:
        raise FileNotFoundError(f"No fold_* feature directories found in {feature_dir}.")

    temps = load_temperatures(temperatures_json, fold_ids=fold_ids) if temperatures_json else {f: 1.0 for f in fold_ids}
    models_by_fold: Dict[int, torch.nn.Module] = {}
    patient_bags: List[Dict[str, Any]] = []

    for fid in fold_ids:
        npz_path = feature_dir / f"fold_{fid}" / "features.npz"
        bags, _ = load_feature_bags(npz_path, include_image_prob=True)
        for bag in bags:
            if bag["split"] == "test":
                patient_bags.append(
                    {
                        "patient_id": bag["patient_id"],
                        "label": int(bag["label"]),
                        "fold": fid,
                        "features": bag["x"],
                        "image_keys": bag["image_keys"],
                    }
                )

        agg_candidates = [
            aggregator_dir / f"fold_{fid}" / f"fold_{fid}_best_aggregator.pth",
            aggregator_dir / f"fold_{fid}" / "best_aggregator.pth",
            aggregator_dir / f"fold_{fid}_best_aggregator.pth",
        ]
        agg_ckpt = next((p for p in agg_candidates if p.is_file()), None)
        if agg_ckpt is None:
            raise FileNotFoundError(f"Missing aggregator checkpoint for fold {fid} in {aggregator_dir}.")
        agg_model, _ = load_aggregator_checkpoint(agg_ckpt, device=device, eval_mode=True, freeze=True)
        models_by_fold[fid] = agg_model

    return patient_bags, models_by_fold, temps


def _run_q2_and_deletion(
    feature_dir: Path,
    aggregator_dir: Path,
    temperatures_json: Path | None,
    *,
    run_q2: bool,
    run_deletion: bool,
    threshold: float,
    n_draws: int,
    n_boot: int,
    seed: int,
    device_str: str,
) -> Dict[str, Any]:
    device = get_device(device_str)
    bags, models_by_fold, temps = _load_oof_feature_bags_and_models(
        feature_dir, aggregator_dir, temperatures_json, device
    )

    @torch.inference_mode()
    def score_bag_fn(subset_features: np.ndarray, fold: int | None) -> tuple[float, float]:
        fid = int(fold) if fold is not None else min(models_by_fold)
        x = torch.as_tensor(subset_features, dtype=torch.float32, device=device)
        logits, _ = models_by_fold[fid](x)
        logits_np = logits.detach().float().cpu().numpy()
        p_raw = float(softmax_with_temperature(logits_np, 1.0)[1])
        p_cal = float(softmax_with_temperature(logits_np, temps[fid])[1])
        return p_raw, p_cal

    @torch.inference_mode()
    def score_with_attention_fn(subset_features: np.ndarray, fold: int | None) -> tuple[float, np.ndarray]:
        fid = int(fold) if fold is not None else min(models_by_fold)
        x = torch.as_tensor(subset_features, dtype=torch.float32, device=device)
        logits, weights = models_by_fold[fid](x)
        logits_np = logits.detach().float().cpu().numpy()
        p_cal = float(softmax_with_temperature(logits_np, temps[fid])[1])
        return p_cal, weights.detach().float().cpu().numpy()

    out: Dict[str, Any] = {}
    if run_q2:
        out["q2_image_budget"] = analyze_image_budget_curve(
            bags,
            score_bag_fn,
            n_draws=n_draws,
            n_boot=n_boot,
            threshold=threshold,
            seed=seed,
        )
    if run_deletion:
        out["attention_deletion"] = analyze_attention_deletion(
            bags,
            score_with_attention_fn,
            n_random=n_draws,
            n_boot=n_boot,
            seed=seed,
        )
    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run EchinoMIL evaluation metrics, calibration/triage, DeLong/permutation tests, and Q1/Q2/Q3 analyses."
    )
    parser.add_argument(
        "--task",
        choices=("summary", "compare", "q1", "q2", "q3", "attention_deletion"),
        required=True,
        help="Evaluation analysis to execute.",
    )
    parser.add_argument("--predictions-csv", type=Path, default=None, help="Patient predictions CSV (summary / q3 static).")
    parser.add_argument("--video-predictions-csv", type=Path, default=None, help="External video predictions CSV (q3).")
    parser.add_argument("--predictions-a-csv", type=Path, default=None, help="Model A predictions CSV (compare).")
    parser.add_argument("--predictions-b-csv", type=Path, default=None, help="Model B predictions CSV (compare).")
    parser.add_argument("--image-predictions-csv", type=Path, default=None, help="Stage-1 OOF image predictions CSV (q1).")
    parser.add_argument("--feature-dir", type=Path, default=None, help="Stage-1 fold_*/features.npz dir (q2 / attention_deletion).")
    parser.add_argument("--aggregator-dir", type=Path, default=None, help="Stage-2 checkpoints dir (q2 / attention_deletion).")
    parser.add_argument("--temperatures-json", type=Path, default=None, help="Fold temperatures JSON (q2 / attention_deletion).")
    parser.add_argument("--prob-col", type=str, default=None, help="Optional probability column name override.")
    parser.add_argument("--subgroup-col", type=str, default=None, help="Optional subgroup column for Q3 static evaluation.")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Fixed binary threshold (default: 0.5).")
    parser.add_argument("--n-draws", type=int, default=100, help="Random draws for Q1/Q2/deletion (default: 100).")
    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples (default: 2000).")
    parser.add_argument("--n-perm", type=int, default=2000, help="Paired permutation swaps (default: 2000).")
    parser.add_argument("--seed", type=int, default=44, help="Random seed (default: 44).")
    parser.add_argument("--device", type=str, default="auto", help="Compute device for Q2/deletion.")
    parser.add_argument("--output-json", type=Path, required=True, help="Output JSON path for evaluation results.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    ensure_dir(args.output_json.parent)

    if args.task == "summary":
        if args.predictions_csv is None:
            raise ValueError("--predictions-csv is required for --task summary.")
        payload = _run_summary_and_calibration(
            args.predictions_csv,
            prob_col=args.prob_col,
            threshold=args.threshold,
            n_boot=args.n_boot,
            seed=args.seed,
        )
    elif args.task == "compare":
        if args.predictions_a_csv is None or args.predictions_b_csv is None:
            raise ValueError("--predictions-a-csv and --predictions-b-csv are required for --task compare.")
        payload = _run_compare(
            args.predictions_a_csv,
            args.predictions_b_csv,
            prob_col=args.prob_col,
            threshold=args.threshold,
            n_boot=args.n_boot,
            n_perm=args.n_perm,
            seed=args.seed,
        )
    elif args.task == "q1":
        if args.image_predictions_csv is None:
            raise ValueError("--image-predictions-csv is required for --task q1.")
        payload = _run_q1(
            args.image_predictions_csv,
            threshold=args.threshold,
            n_draws=args.n_draws,
            seed=args.seed,
        )
    elif args.task in {"q2", "attention_deletion"}:
        if args.feature_dir is None or args.aggregator_dir is None:
            raise ValueError("--feature-dir and --aggregator-dir are required for q2/attention_deletion.")
        payload = _run_q2_and_deletion(
            args.feature_dir,
            args.aggregator_dir,
            args.temperatures_json,
            run_q2=(args.task == "q2"),
            run_deletion=(args.task == "attention_deletion"),
            threshold=args.threshold,
            n_draws=args.n_draws,
            n_boot=args.n_boot,
            seed=args.seed,
            device_str=args.device,
        )
    elif args.task == "q3":
        if args.predictions_csv is None:
            raise ValueError("--predictions-csv (external static predictions) is required for --task q3.")
        static_rows = _load_patient_rows(args.predictions_csv, prob_col=args.prob_col)
        video_rows = (
            _load_patient_rows(args.video_predictions_csv, prob_col=args.prob_col)
            if args.video_predictions_csv is not None
            else None
        )
        payload = analyze_external_cohorts(
            static_rows=static_rows,
            video_rows=video_rows,
            threshold=args.threshold,
            subgroup_col=args.subgroup_col,
            n_boot=args.n_boot,
            seed=args.seed,
        )
    else:
        raise ValueError(f"Unsupported task: {args.task}")

    save_json(args.output_json, payload)
    print(json.dumps({"task": args.task, "output_json": str(args.output_json)}, indent=2))


if __name__ == "__main__":
    main()
