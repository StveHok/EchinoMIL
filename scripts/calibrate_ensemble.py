#!/usr/bin/env python3
"""Fit and apply inner-validation scalar temperature scaling to fold logits.

Supports two workflows:
1. Internal 5-fold CV calibration (``--mode cv``): reads per-fold inner-val and
   outer-test patient logits from an aggregator output directory (or CSV), fits
   one positive temperature ``T_k`` per fold on inner-val logits minimizing NLL,
   applies ``T_k`` to inner-val and outer-test logits, and writes
   ``temperatures.json`` + calibrated OOF predictions CSV.
2. External ensemble calibration (``--mode ensemble``): reads per-fold external
   patient logits CSV and ``temperatures.json``, scales each fold's logits by
   its fold temperature, averages the calibrated CE probabilities across folds,
   and classifies at the fixed threshold ``0.5`` (AE=0, CE=1).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from echinomil.calibration.temperature import (
    DEFAULT_THRESHOLD,
    calibrate_fold_logits,
    ensemble_calibrated_probabilities,
    load_temperatures,
    save_temperatures,
)


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv_rows(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def _parse_label(value: Any) -> int:
    text = str(value).strip().upper()
    if text in {"0", "AE"}:
        return 0
    if text in {"1", "CE"}:
        return 1
    raise ValueError(f"Unsupported label value: {value!r}")


def _extract_logits(rows: Sequence[Dict[str, str]]) -> np.ndarray:
    return np.asarray(
        [[float(r["logit_ae"]), float(r["logit_ce"])] for r in rows],
        dtype=np.float64,
    )


def run_cv_calibration(
    logits_csv: Path,
    output_dir: Path,
    *,
    preserve_order: bool = False,
    threshold: float = DEFAULT_THRESHOLD,
) -> Dict[str, Any]:
    """Fit inner-val temperatures per fold and export calibrated OOF predictions."""
    rows = _read_csv_rows(logits_csv)
    if not rows:
        raise ValueError(f"No rows found in {logits_csv}")

    fold_col = "fold" if "fold" in rows[0] else "fold_id"
    folds = sorted({int(r[fold_col]) for r in rows})
    temperatures: Dict[int, float] = {}
    fold_summaries: List[Dict[str, Any]] = []
    calibrated_rows: List[Dict[str, Any]] = []

    for fold_id in folds:
        fold_rows = [r for r in rows if int(r[fold_col]) == fold_id]
        val_rows = [r for r in fold_rows if str(r["split"]).strip().lower() == "val"]
        test_rows = [r for r in fold_rows if str(r["split"]).strip().lower() == "test"]
        if not val_rows:
            raise ValueError(f"Fold {fold_id} has no inner-validation ('val') rows.")

        val_logits = _extract_logits(val_rows)
        val_labels = np.asarray([_parse_label(r["label"]) for r in val_rows], dtype=np.int64)
        test_logits = _extract_logits(test_rows) if test_rows else None
        test_labels = (
            np.asarray([_parse_label(r["label"]) for r in test_rows], dtype=np.int64)
            if test_rows
            else None
        )

        cal = calibrate_fold_logits(
            val_logits,
            val_labels,
            test_logits=test_logits,
            test_labels=test_labels,
            preserve_order=preserve_order,
        )
        temp = float(cal["temperature"])
        temperatures[fold_id] = temp

        fold_summary: Dict[str, Any] = {
            "fold": fold_id,
            "temperature": temp,
            "n_val": cal["n_val"],
            "val_nll_raw": cal["val_nll_raw"],
            "val_nll_calibrated": cal["val_nll_calibrated"],
            "val_brier_raw": cal["val_brier_raw"],
            "val_brier_calibrated": cal["val_brier_calibrated"],
        }
        if test_rows:
            fold_summary.update(
                {
                    "n_test": cal["n_test"],
                    "test_nll_raw": cal["test_nll_raw"],
                    "test_nll_calibrated": cal["test_nll_calibrated"],
                    "test_brier_raw": cal["test_brier_raw"],
                    "test_brier_calibrated": cal["test_brier_calibrated"],
                }
            )
        fold_summaries.append(fold_summary)

        for idx, row in enumerate(val_rows):
            prob_raw = float(cal["val_ce_prob_raw"][idx])
            prob_cal = float(cal["val_ce_prob_calibrated"][idx])
            pred = int(prob_cal >= threshold)
            calibrated_rows.append(
                {
                    "patient_id": row["patient_id"],
                    "label": _parse_label(row["label"]),
                    "fold": fold_id,
                    "split": "val",
                    "n_images": int(row.get("n_images", row.get("num_images", 0))),
                    "logit_ae": float(row["logit_ae"]),
                    "logit_ce": float(row["logit_ce"]),
                    "temperature": temp,
                    "prob_ce_raw": prob_raw,
                    "prob_ce": prob_cal,
                    "pred_label": pred,
                    "pred_class": "CE" if pred == 1 else "AE",
                }
            )
        for idx, row in enumerate(test_rows):
            prob_raw = float(cal["test_ce_prob_raw"][idx])
            prob_cal = float(cal["test_ce_prob_calibrated"][idx])
            pred = int(prob_cal >= threshold)
            calibrated_rows.append(
                {
                    "patient_id": row["patient_id"],
                    "label": _parse_label(row["label"]),
                    "fold": fold_id,
                    "split": "test",
                    "n_images": int(row.get("n_images", row.get("num_images", 0))),
                    "logit_ae": float(row["logit_ae"]),
                    "logit_ce": float(row["logit_ce"]),
                    "temperature": temp,
                    "prob_ce_raw": prob_raw,
                    "prob_ce": prob_cal,
                    "pred_label": pred,
                    "pred_class": "CE" if pred == 1 else "AE",
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    temps_path = save_temperatures(
        temperatures,
        output_dir / "temperatures.json",
        metadata={"source_logits_csv": logits_csv.name, "preserve_order": preserve_order},
    )
    fieldnames = [
        "patient_id",
        "label",
        "fold",
        "split",
        "n_images",
        "logit_ae",
        "logit_ce",
        "temperature",
        "prob_ce_raw",
        "prob_ce",
        "pred_label",
        "pred_class",
    ]
    all_csv = output_dir / "calibrated_predictions_all.csv"
    _write_csv_rows(all_csv, calibrated_rows, fieldnames)
    oof_rows = [r for r in calibrated_rows if r["split"] == "test"]
    oof_csv = output_dir / "calibrated_oof_predictions.csv"
    if oof_rows:
        _write_csv_rows(oof_csv, oof_rows, fieldnames)

    summary = {
        "mode": "cv",
        "threshold": float(threshold),
        "temperatures": temperatures,
        "folds": fold_summaries,
        "temperatures_json": str(temps_path),
        "calibrated_predictions_csv": str(all_csv),
        "calibrated_oof_csv": str(oof_csv) if oof_rows else None,
    }
    with (output_dir / "calibration_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return summary


def run_ensemble_calibration(
    logits_csv: Path,
    temperatures_json: Path,
    output_dir: Path,
    *,
    threshold: float = DEFAULT_THRESHOLD,
) -> Dict[str, Any]:
    """Apply saved fold temperatures to external per-fold logits and average CE probs."""
    rows = _read_csv_rows(logits_csv)
    if not rows:
        raise ValueError(f"No rows found in {logits_csv}")

    fold_col = "fold" if "fold" in rows[0] else "fold_id"
    folds = sorted({int(r[fold_col]) for r in rows})
    temp_map = load_temperatures(temperatures_json, fold_ids=folds)

    by_patient: Dict[str, Dict[int, Dict[str, str]]] = {}
    for row in rows:
        pid = row["patient_id"]
        by_patient.setdefault(pid, {})[int(row[fold_col])] = row

    patients = sorted(by_patient)
    fold_logits_list: List[np.ndarray] = []
    temps_list: List[float] = []
    for fid in folds:
        missing = [p for p in patients if fid not in by_patient[p]]
        if missing:
            raise ValueError(f"Fold {fid} missing predictions for patients: {missing[:5]}")
        fold_logits_list.append(_extract_logits([by_patient[p][fid] for p in patients]))
        temps_list.append(temp_map[fid])

    ens = ensemble_calibrated_probabilities(fold_logits_list, temps_list, threshold=threshold)
    has_label = "label" in rows[0] and str(rows[0]["label"]).strip() != ""

    out_rows: List[Dict[str, Any]] = []
    for idx, pid in enumerate(patients):
        ref = by_patient[pid][folds[0]]
        item: Dict[str, Any] = {
            "patient_id": pid,
            "label": _parse_label(ref["label"]) if has_label else "",
            "fold": "ensemble",
            "n_images": int(ref.get("n_images", ref.get("num_images", 0))),
            "prob_ce_raw": float(ens["ensemble_raw_ce_prob"][idx]),
            "prob_ce": float(ens["ensemble_ce_prob"][idx]),
            "fold_prob_sd": float(ens["fold_ce_prob_sd"][idx]),
            "pred_label": int(ens["predicted_numeric"][idx]),
            "pred_class": str(ens["predicted_class"][idx]),
        }
        for f_pos, fid in enumerate(folds):
            item[f"fold_{fid}_prob_ce"] = float(ens["fold_ce_probs_calibrated"][f_pos, idx])
        out_rows.append(item)

    output_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "patient_id",
        "label",
        "fold",
        "n_images",
        "prob_ce_raw",
        "prob_ce",
        "fold_prob_sd",
        "pred_label",
        "pred_class",
        *[f"fold_{fid}_prob_ce" for fid in folds],
    ]
    out_csv = output_dir / "ensemble_calibrated_predictions.csv"
    _write_csv_rows(out_csv, out_rows, fieldnames)
    summary = {
        "mode": "ensemble",
        "n_patients": len(patients),
        "folds": folds,
        "temperatures": {str(f): temp_map[f] for f in folds},
        "threshold": float(threshold),
        "predictions_csv": str(out_csv),
    }
    with (output_dir / "ensemble_calibration_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit/apply inner-validation scalar temperature scaling to patient MIL logits."
    )
    parser.add_argument(
        "--mode",
        choices=("cv", "ensemble"),
        default="cv",
        help="cv: fit T on inner-val and apply to outer-test; ensemble: apply saved T to external fold logits.",
    )
    parser.add_argument(
        "--logits-csv",
        type=Path,
        required=True,
        help="CSV containing patient_id, fold, [split], [label], logit_ae, logit_ce.",
    )
    parser.add_argument(
        "--temperatures-json",
        type=Path,
        default=None,
        help="Required for --mode ensemble: JSON file with per-fold scalar temperatures.",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Fixed binary decision threshold (default: 0.5).",
    )
    parser.add_argument(
        "--preserve-order",
        action="store_true",
        help="Apply float64 tie-breaking to preserve raw weak ordering under extreme saturation.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mode == "cv":
        summary = run_cv_calibration(
            args.logits_csv,
            args.output_dir,
            preserve_order=args.preserve_order,
            threshold=args.threshold,
        )
    else:
        if args.temperatures_json is None:
            raise ValueError("--temperatures-json is required when --mode ensemble.")
        summary = run_ensemble_calibration(
            args.logits_csv,
            args.temperatures_json,
            args.output_dir,
            threshold=args.threshold,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
