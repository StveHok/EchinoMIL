#!/usr/bin/env python3
"""Run single-fold or 5-fold calibrated EchinoMIL inference on static images, videos, or manifests."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from echinomil.calibration.temperature import DEFAULT_THRESHOLD
from echinomil.inference.predictor import EchinoMILPredictor
from echinomil.utils import ensure_dir, save_json


def _write_attention_table(path: Path, result: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["patient_id", "frame_index", "frame_id", "frame_prob_ce_raw", "attention_weight"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for idx, (fid, fp, w) in enumerate(
            zip(result["frame_ids"], result["frame_probs_raw"], result["attention_weights"])
        ):
            writer.writerow(
                {
                    "patient_id": result["patient_id"],
                    "frame_index": idx,
                    "frame_id": fid,
                    "frame_prob_ce_raw": round(float(fp), 6),
                    "attention_weight": round(float(w), 6),
                }
            )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrated EchinoMIL patient-level inference (static images, sweep videos, or CSV manifest)."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--static-dir", type=Path, help="Directory of static ultrasound images for one patient.")
    source.add_argument("--images", type=Path, nargs="+", help="Explicit list of static ultrasound image paths.")
    source.add_argument("--videos", type=Path, nargs="+", help="One or more ultrasound sweep video files for one patient.")
    source.add_argument("--manifest-csv", type=Path, help="De-identified batch cohort CSV manifest.")

    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Unified directory containing encoders/ and aggregators/ (plus optional temperatures.json).",
    )
    parser.add_argument("--encoder-dir", type=Path, default=None, help="Directory with fold_*/best_model.pth.")
    parser.add_argument("--aggregator-dir", type=Path, default=None, help="Directory with fold_*/fold_*_best_aggregator.pth.")
    parser.add_argument("--temperatures-json", type=Path, default=None, help="JSON file with per-fold scalar temperatures.")
    parser.add_argument("--folds", type=str, default="all", help="Comma-separated fold indices or 'all'.")
    parser.add_argument("--patient-id", type=str, default="PATIENT", help="Patient ID for single-patient inference.")
    parser.add_argument(
        "--modality",
        choices=("static", "video"),
        default="static",
        help="Modality for --manifest-csv batch inference (default: static).",
    )
    parser.add_argument("--base-dir", type=Path, default=None, help="Optional base directory for relative manifest paths.")
    parser.add_argument("--budget", type=int, default=8, help="Video frame budget (1, 2, 4, 8, or 16; default: 8).")
    parser.add_argument("--phase", type=float, default=None, help="Optional video sampling phase shift in (-0.5, 0.5).")
    parser.add_argument("--no-roi", action="store_true", help="Disable deterministic ROI crop (if images are pre-cropped).")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Fixed binary threshold (default: 0.5).")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', 'cuda').")
    parser.add_argument("--no-strict-fp32", action="store_true", help="Allow TF32 instead of strict FP32.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to write JSON/CSV prediction outputs.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    folds = (
        None
        if args.folds.strip().lower() == "all"
        else [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    )

    if args.checkpoint_dir is not None:
        predictor = EchinoMILPredictor.from_checkpoint_dir(
            checkpoint_dir=args.checkpoint_dir,
            temperatures=args.temperatures_json,
            folds=folds,
            device=args.device,
            strict_fp32=not args.no_strict_fp32,
            threshold=args.threshold,
        )
    elif args.encoder_dir is not None and args.aggregator_dir is not None:
        predictor = EchinoMILPredictor.from_checkpoints(
            encoder_dir=args.encoder_dir,
            aggregator_dir=args.aggregator_dir,
            temperatures=args.temperatures_json,
            folds=folds,
            device=args.device,
            strict_fp32=not args.no_strict_fp32,
            threshold=args.threshold,
        )
    else:
        raise ValueError("Provide either --checkpoint-dir or both --encoder-dir and --aggregator-dir.")

    out_dir = ensure_dir(args.output_dir)

    if args.manifest_csv is not None:
        pred_csv = out_dir / "predictions.csv"
        attn_csv = out_dir / "attention_weights.csv"
        results = predictor.predict_manifest(
            args.manifest_csv,
            modality=args.modality,
            apply_roi=not args.no_roi,
            budget=args.budget,
            phase=args.phase,
            base_dir=args.base_dir,
            output_csv=pred_csv,
            attention_csv=attn_csv,
        )
        summary = {
            "n_patients": len(results),
            "modality": args.modality,
            "threshold": float(args.threshold),
            "predictions_csv": str(pred_csv),
            "attention_csv": str(attn_csv),
        }
        save_json(out_dir / "inference_summary.json", summary)
        print(json.dumps(summary, indent=2))
        return

    if args.static_dir is not None:
        pid = args.patient_id if args.patient_id != "PATIENT" else args.static_dir.name
        result = predictor.predict_static_images(
            args.static_dir,
            apply_roi=not args.no_roi,
            patient_id=pid,
        )
    elif args.images is not None:
        result = predictor.predict_static_images(
            args.images,
            apply_roi=not args.no_roi,
            patient_id=args.patient_id,
        )
    else:
        result = predictor.predict_videos(
            args.videos,
            budget=args.budget,
            phase=args.phase,
            patient_id=args.patient_id,
        )

    pred_json = out_dir / f"{result['patient_id']}_prediction.json"
    attn_csv = out_dir / f"{result['patient_id']}_attention.csv"
    save_json(pred_json, result)
    _write_attention_table(attn_csv, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
