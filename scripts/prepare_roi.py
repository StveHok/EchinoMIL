#!/usr/bin/env python3
"""Deterministic ultrasound ROI cropping, exact SHA-256 deduplication, and near-duplicate screening."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from PIL import Image

from echinomil.data.dedup import (
    compute_dhash,
    compute_phash,
    deduplicate_manifest,
    screen_cross_patient_near_duplicates,
)
from echinomil.data.roi import DEFAULT_ROI_CONFIG, preprocess_image_file
from echinomil.utils import ensure_dir, load_yaml, save_json


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_prepare_roi(
    manifest_csv: Path,
    output_dir: Path,
    *,
    base_dir: Path | None = None,
    input_size: int = 224,
    roi_kwargs: Dict[str, Any] | None = None,
    dhash_threshold: int = 5,
    phash_threshold: int = 6,
    skip_near_dup: bool = False,
) -> Dict[str, Any]:
    """Crop ultrasound ROIs for a manifest, deduplicate by SHA-256, and screen near-duplicates."""
    out_root = ensure_dir(output_dir)
    roi_dir = ensure_dir(out_root / "roi_images")
    src_base = base_dir if base_dir is not None else manifest_csv.parent
    roi_params = {**DEFAULT_ROI_CONFIG.to_dict(), **(roi_kwargs or {})}

    with manifest_csv.open("r", encoding="utf-8", newline="") as handle:
        raw_rows = list(csv.DictReader(handle))
    if not raw_rows:
        raise ValueError(f"Input manifest is empty: {manifest_csv}")

    processed_rows: List[Dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        pid = str(row.get("patient_id") or row.get("group_id") or "").strip()
        if not pid:
            raise ValueError(f"Row {idx} missing patient_id.")
        src_raw = Path(str(row["image_path"]))
        src_path = src_raw if src_raw.is_absolute() else (src_base / src_raw).resolve()
        dst_name = f"{src_path.stem}.png"
        dst_path = roi_dir / pid / dst_name
        if dst_path.exists():
            dst_path = roi_dir / pid / f"{src_path.stem}_{idx:04d}.png"

        meta = preprocess_image_file(
            src_path,
            dst_path,
            input_size=int(input_size),
            overwrite=True,
            **roi_params,
        )
        with Image.open(dst_path) as roi_img:
            dhash_hex = f"{compute_dhash(roi_img):016x}"
            phash_hex = f"{compute_phash(roi_img):016x}"

        rel_roi = dst_path.relative_to(out_root).as_posix()
        item = dict(row)
        item["patient_id"] = pid
        item["image_path"] = rel_roi
        item["roi_path"] = rel_roi
        item["image_key"] = str(row.get("image_key") or dst_path.name)
        item["roi_box"] = meta["roi_box_str"]
        item["roi_status"] = meta["roi_status"]
        item["dhash"] = dhash_hex
        item["phash"] = phash_hex
        processed_rows.append(item)

    deduped_rows, dedup_report, dedup_summary = deduplicate_manifest(
        processed_rows,
        base_dir=out_root,
        path_col="roi_path",
        patient_col="patient_id",
    )

    near_dup_candidates: List[Dict[str, Any]] = []
    near_dup_summary: Dict[str, Any] = {
        "frames_hashed": len(deduped_rows),
        "dhash_threshold": int(dhash_threshold),
        "phash_threshold": int(phash_threshold),
        "candidate_frame_pairs": 0,
        "candidate_patient_pairs": 0,
        "skipped": bool(skip_near_dup),
    }
    if not skip_near_dup:
        near_dup_candidates, near_dup_summary = screen_cross_patient_near_duplicates(
            deduped_rows,
            base_dir=out_root,
            path_col="roi_path",
            patient_col="patient_id",
            dhash_threshold=int(dhash_threshold),
            phash_threshold=int(phash_threshold),
        )

    manifest_out = out_root / "roi_manifest.csv"
    if deduped_rows:
        _write_csv(manifest_out, deduped_rows, list(deduped_rows[0].keys()))
    if dedup_report:
        _write_csv(out_root / "dedup_report.csv", dedup_report, list(dedup_report[0].keys()))
    near_dup_fields = [
        "left_patient_id",
        "right_patient_id",
        "left_label",
        "right_label",
        "left_accession_id",
        "right_accession_id",
        "left_image_path",
        "right_image_path",
        "dhash_distance",
        "phash_distance",
        "same_accession",
    ]
    _write_csv(out_root / "near_duplicates.csv", near_dup_candidates, near_dup_fields)

    summary = {
        "input_manifest": manifest_csv.name,
        "output_manifest": manifest_out.name,
        "input_size": int(input_size),
        "roi_params": roi_params,
        "exact_deduplication": dedup_summary,
        "cross_patient_near_duplicates": near_dup_summary,
    }
    save_json(out_root / "roi_dedup_summary.json", summary)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply deterministic ultrasound ROI crop, exact SHA-256 dedup, and dHash/pHash screening."
    )
    parser.add_argument("--manifest-csv", type=Path, required=True, help="Raw de-identified image manifest CSV.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for ROI images and reports.")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config specifying roi/input_size.")
    parser.add_argument("--base-dir", type=Path, default=None, help="Base directory for relative image paths.")
    parser.add_argument("--input-size", type=int, default=None, help="Square resized ROI side length (default: 224).")
    parser.add_argument("--dhash-threshold", type=int, default=5, help="Cross-patient dHash threshold (default: 5).")
    parser.add_argument("--phash-threshold", type=int, default=6, help="Cross-patient pHash threshold (default: 6).")
    parser.add_argument(
        "--skip-near-dup",
        action="store_true",
        help="Skip O(N^2) cross-patient perceptual near-duplicate screening.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_yaml(args.config) if args.config is not None else {}
    roi_kwargs = cfg.get("roi", {}) if isinstance(cfg.get("roi"), dict) else {}
    input_size = args.input_size
    if input_size is None:
        stage1 = cfg.get("stage1", {}) if isinstance(cfg.get("stage1"), dict) else {}
        input_size = int(stage1.get("input_size", 224))

    summary = run_prepare_roi(
        manifest_csv=args.manifest_csv,
        output_dir=args.output_dir,
        base_dir=args.base_dir,
        input_size=int(input_size),
        roi_kwargs=roi_kwargs,
        dhash_threshold=args.dhash_threshold,
        phash_threshold=args.phash_threshold,
        skip_near_dup=args.skip_near_dup,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
